#include "TaskData.hpp"

namespace vision
{
    /// 验证 BGR24 图像尺寸、正 stride 和受控内存规模；裸指针的实际可读长度仍由调用方保证。
    void ValidateImage(ImageView image)
    {
        require(image.pixels && image.width > 0 && image.height > 0 && image.width <= 16384 &&
                    image.height <= 16384 && image.stride >= image.width * 3,
                "Invalid BGR image dimensions/stride");
        require(size_t(image.width) * image.height * 3 <= 256ULL * 1024 * 1024,
                "Image exceeds 256 MiB limit");
    }

    /// 校验本次阈值有限且处于合法范围，结果上限不得超过模型初始化配置。
    void ValidateOptions(const VtOptions &opt, const VtConfig &config)
    {
        require(std::isfinite(opt.confidence) && opt.confidence >= 0 && opt.confidence <= 1 &&
                    std::isfinite(opt.iou) && opt.iou >= 0 && opt.iou <= 1,
                "Thresholds must be in [0,1]");
        require(opt.max_detections > 0 && opt.max_detections <= config.max_detections,
                "Invalid result limit");
    }

    /// 核验 engine 的 batch 范围及每张输入，并限制整批原图字节数，避免无约束分配。
    void ValidateBatch(const ImageView *images, int count, const VtBatchInfo &info)
    {
        require(images && count >= info.min_batch && count <= info.max_batch,
                "Image count is outside engine batch range");
        size_t total = 0;
        for (int i = 0; i < count; ++i)
        {
            ValidateImage(images[i]);
            total += size_t(images[i].width) * images[i].height * 3;
        }
        require(total <= 512ULL * 1024 * 1024, "Batch source pixels exceed 512 MiB; reduce batch size");
    }

    // 插值用取整尺寸，还原框用连续 gain；二者混用会在图像边缘产生坐标偏差。
    /// 计算整数缩放/居中 padding 和连续坐标比例；采样用 resizedWidth/resizedHeight，坐标恢复用 scaleX/scaleY。
    Geometry LetterboxGeometry(int w, int h, const VtConfig &config)
    {
        Geometry g;
        double gain = std::min(double(config.width) / w, double(config.height) / h);
        g.resizedWidth = std::max(1, static_cast<int>(std::nearbyint(w * gain)));
        g.resizedHeight = std::max(1, static_cast<int>(std::nearbyint(h * gain)));
        g.left = (config.width - g.resizedWidth) / 2;
        g.top = (config.height - g.resizedHeight) / 2;
        g.scaleX = g.scaleY = std::min(float(config.width) / w, float(config.height) / h);
        return g;
    }

    /// 初始化结果身份和置信度；mask_offset=-1 表示没有掩膜，后续任务再填充坐标和偏移。
    VtObject Identity(const Candidate &a)
    {
        VtObject o{};
        o.class_id = a.cls;
        o.confidence = a.score;
        o.mask_offset = -1;
        return o;
    }

    /// 由模型空间 cx/cy/w/h 去除 Letterbox 后还原原图；轴对齐框可裁边，OBB 传 clip=false。
    VtObject RestoreRectangle(const Candidate &a, const Geometry &g, int w, int h, bool clip)
    {
        VtObject o = Identity(a);

        float x1 = (a.box[0] - a.box[2] / 2 - g.left) / g.scaleX,
              y1 = (a.box[1] - a.box[3] / 2 - g.top) / g.scaleY;
        float x2 = (a.box[0] + a.box[2] / 2 - g.left) / g.scaleX,
              y2 = (a.box[1] + a.box[3] / 2 - g.top) / g.scaleY;
        if (clip)
        {
            x1 = std::clamp(x1, 0.f, float(w));
            x2 = std::clamp(x2, 0.f, float(w));
            y1 = std::clamp(y1, 0.f, float(h));
            y2 = std::clamp(y2, 0.f, float(h));
        }
        o.cx = (x1 + x2) / 2;
        o.cy = (y1 + y2) / 2;
        o.width = x2 - x1;
        o.height = y2 - y1;
        return o;
    }

    /// 在同一坐标系下计算轴对齐框交并比；epsilon 防止零面积分母。
    float BoxIoU(const Candidate &a, const Candidate &b)
    {
        float x = std::max(0.f, std::min(a.box[0] + a.box[2] / 2, b.box[0] + b.box[2] / 2) -
                                    std::max(a.box[0] - a.box[2] / 2, b.box[0] - b.box[2] / 2));
        float y = std::max(0.f, std::min(a.box[1] + a.box[3] / 2, b.box[1] + b.box[3] / 2) -
                                    std::max(a.box[1] - a.box[3] / 2, b.box[1] - b.box[3] / 2));
        return x * y / (a.box[2] * a.box[3] + b.box[2] * b.box[3] - x * y + 1e-7f);
    }

    /// 按分数稳定降序并限制候选规模；同分时保留 GPU 解码的原 anchor 顺序。
    void SortCandidates(std::vector<Candidate> &candidates)
    {
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
        // 同分保留 anchor 顺序，NMS 前最多取 30000 个候选，与 Ultralytics 一致。
        if (candidates.size() > 30000)
            candidates.resize(30000);
    }

    // 前置条件：候选已按分数稳定降序。返回指向 candidates 的借用指针，勿修改/销毁原容器。
    /// 输入必须已按分数排序；按类别策略抑制已保留框的重叠项，返回借用 candidates 的指针。
    std::vector<const Candidate *> GreedyNms(const std::vector<Candidate> &candidates, const VtOptions &opt)
    {
        std::vector<const Candidate *> kept;
        kept.reserve(opt.max_detections);
        for (const auto &candidate : candidates)
        {
            bool suppressed = false;
            for (const auto *previous : kept)
                if ((opt.class_agnostic || candidate.cls == previous->cls) &&
                    BoxIoU(candidate, *previous) > opt.iou)
                {
                    suppressed = true;
                    break;
                }
            if (!suppressed)
            {
                kept.push_back(&candidate);
                if (kept.size() >= size_t(opt.max_detections))
                    break;
            }
        }
        return kept;
    }

    /// 去掉原图行 padding 后复制到固定页内存，再异步上传；frame 必须存活到 stream 完成。
    void FrameData::Upload(ImageView source, TensorRtEngine &engine, bool first)
    {
        const size_t bytes = size_t(source.width) * source.height * 3;
        image.reserve(bytes);
        upload.reserve(bytes);
        // 逐行去除输入 stride 的 padding，上传固定页内存；GPU 只读取紧凑 BGR。
        auto *packed = static_cast<uint8_t *>(upload.ptr);
        for (int y = 0; y < source.height; ++y)
            std::memcpy(packed + size_t(y) * source.width * 3, source.pixels + size_t(y) * source.stride,
                        size_t(source.width) * 3);
        if (first)
            engine.Mark(0);
        check(cuMemcpyHtoDAsync(image.ptr, upload.ptr, bytes, engine.stream));
    }

    /// 只扩容新需要的帧槽位，清空本批有效帧结果；已有上传缓冲可继续复用。
    void BatchData::Reset(int count)
    {
        hasFrame = false;
        results.clear();
        while (frames.size() < size_t(count))
            frames.push_back(std::make_unique<FrameData>());
        for (int i = 0; i < count; ++i)
            frames[i]->Reset();
        results.resize(count);
    }

    /// 同步并汇总整批计时，建立逐图借用视图；SDK 应在下一次推理前复制所有输出。
    VtBatchResult BatchData::Result(TensorRtEngine &engine, Clock::time_point start)
    {
        const auto times = engine.Timings(); // 整批同步一次；整批的计时不冒充单张独立延迟。
        const double total = elapsed(start);
        const double postprocess = std::max(0., total - times[0] - times[1]);
        for (size_t i = 0; i < results.size(); ++i)
        {
            auto &frame = *frames[i];
            frame.hasFrame = true;
            results[i] = {frame.objects.data(),
                          frame.points.data(),
                          frame.masks.data(),
                          static_cast<int>(frame.objects.size()),
                          static_cast<int>(frame.points.size()),
                          static_cast<int>(frame.masks.size()),
                          0,
                          times[0],
                          times[1],
                          postprocess,
                          total};
        }
        hasFrame = true;
        return {results.data(), static_cast<int>(results.size()), 1, times[0], times[1], postprocess, total};
    }

    /// 核验 BCN/BNC 特征数，分配可复用的稀疏解码行与固定页下载区。
    void RawHead::Initialize(TensorRtEngine &engine, const VtConfig &config, int featureCount)
    {
        index = engine.Output(3);
        features = featureCount;
        const auto dims = engine.tensors[index].dims;
        require(config.layout == 0 || config.layout == 1, "Raw head requires BCN or BNC layout");
        require(dims.d[0] == engine.BatchSize() && dims.d[config.layout ? 2 : 1] == features,
                "Prediction layout/feature count disagrees with contract");
        anchors = static_cast<int>(dims.d[config.layout ? 1 : 2]);
        rowStep = 7 + features - 4 - config.classes;
        rows.reserve(size_t(anchors) * rowStep * 4);
        download.reserve(size_t(anchors) * rowStep * 4);
    }

    /// 对第 sample 个输出切片执行 CUDA 解码，下载并过滤非法几何；这里不做 NMS。
    std::vector<Candidate> RawHead::Decode(TensorRtEngine &engine, VtConfig config, float threshold,
                                           int sample)
    {
        // GPU 输出稀疏行 [cx,cy,w,h,score,class,anchor,extra...]；未过阈值行 score=-1。
        // 保留 anchor 原始顺序，可复现同分排序，也能在分割中定位对应 mask 系数。
        std::vector<Candidate> candidates;
        auto pred = engine.tensors[index].Sample(sample);
        void *args[] = {&pred, &rows.ptr, &anchors, &features, &config.classes, &config.layout, &threshold};
        engine.Launch("decode", anchors, args);
        check(cuMemcpyDtoHAsync(download.ptr, rows.ptr, size_t(anchors) * rowStep * 4, engine.stream));
        check(cuStreamSynchronize(engine.stream));
        auto data = static_cast<float *>(download.ptr);
        for (int i = 0; i < anchors; i++)
        {
            auto r = data + size_t(i) * rowStep;
            if (r[4] < 0)
                continue;
            if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || !std::isfinite(r[2]) ||
                !std::isfinite(r[3]) || r[2] <= 0 || r[3] <= 0)
                continue;
            Candidate a;
            a.box = {r[0], r[1], r[2], r[3]};
            a.score = r[4];
            a.cls = static_cast<int>(r[5]);
            a.anchor = static_cast<int>(r[6]);
            a.extra.assign(r + 7, r + rowStep);
            if (!std::all_of(a.extra.begin(), a.extra.end(), [](float v) { return std::isfinite(v); }))
                continue;
            candidates.push_back(std::move(a));
        }

        return candidates;
    }
} // namespace vision
