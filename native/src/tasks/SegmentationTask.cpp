#include "SegmentationTask.hpp"

namespace vision
{
    /// 构造分割任务并立即初始化；engine 和专用缓冲区归本实例所有。
    SegmentationTask::SegmentationTask(const wchar_t *path, const wchar_t *runtimePath, VtConfig config)
        : config_(config)
    {
        Initialize(path, runtimePath);
    }

    /// 加载纯 TensorRT plan，并检查分割输出契约（主要特征数：4+类别数+掩膜通道数）。
    void SegmentationTask::Initialize(const wchar_t *path, const wchar_t *runtimePath)
    {
        // 加载 engine 后，由本任务验证输入、输出张量的实际形状。
        require(config_.task == 2, "Wrong task configuration");
        engine_.Initialize(path, runtimePath, config_.device);
        Current current(engine_.Context());
        input_ = engine_.Input(config_.width, config_.height);
        require(engine_.tensors.size() == 3, "Unexpected tensor count");
        head_.Initialize(engine_, config_, 4 + config_.classes + config_.mask_channels);
        proto_ = engine_.Output(4);
        const auto dims = engine_.tensors[proto_].dims;
        require(dims.d[0] == engine_.BatchSize() && dims.d[1] == config_.mask_channels,
                "Prototype contract mismatch");
    }

    /// 单图兼容入口；复用 DetectBatch 后取第 0 项，返回内存仍由本实例拥有。
    VtResult SegmentationTask::Detect(ImageView image, const VtOptions &options)
    {
        // 原单图接口复用批量入口；固定 B>1 的 engine 会明确拒绝单图，不能悄悄串行推理。
        return DetectBatch(&image, 1, options).items[0];
    }

    /// 执行入口：校验参数 → 设置 B → 逐图前处理 → 整批一次 TensorRT → 逐图后处理。
    /// 返回的是借用 batch_ 的视图；调用方必须在下一次推理/销毁前复制。
    VtBatchResult SegmentationTask::DetectBatch(const ImageView *images, int count, const VtOptions &options)
    {
        Current current(engine_.Context());
        SynchronizeOnExit synchronize{engine_.stream};
        const auto start = Clock::now();
        batch_.hasFrame = false;
        ValidateBatch(images, count, engine_.BatchInfo());
        ValidateOptions(options, config_);
        engine_.SetBatchSize(count);
        batch_.Reset(count);
        // 每张图保留自己的几何、上传区和输出容器；输入可以具有不同原始分辨率。
        for (int sample = 0; sample < count; ++sample)
            Preprocess(images[sample], *batch_.frames[sample], sample);
        RunInference(); // 整批只提交一次 enqueueV3；并非循环调用单图 Detect。
        for (int sample = 0; sample < count; ++sample)
            Postprocess(images[sample], options, *batch_.frames[sample], sample);
        return batch_.Result(engine_, start);
    }

    /// 处理第 sample 张原图，把 RGB/NCHW/归一化输入写入对应 batch 切片；frame 保存本图几何和上传区。
    void SegmentationTask::Preprocess(ImageView image, FrameData &frame, int sample)
    {
        // Letterbox 保持长宽比，114 填充；GPU 融合 BGR→RGB、HWC→NCHW、/255。
        frame.geometry = LetterboxGeometry(image.width, image.height, config_);
        frame.Upload(image, engine_, sample == 0);
        auto &g = frame.geometry;
        int packedStride = image.width * 3;
        auto input = engine_.tensors[input_].Sample(sample);
        void *args[] = {&frame.image.ptr, &image.width,    &image.height,   &packedStride,    &input,
                        &config_.width,   &config_.height, &g.resizedWidth, &g.resizedHeight, &g.left,
                        &g.top,           &g.cropX,        &g.cropY};
        engine_.Launch("preprocess", config_.width * config_.height, args);
        engine_.Mark(1);
    }

    /// 沿同一 CUDA stream 提交一次完整 batch，依赖此前前处理；同步及输出读取在后处理/计时阶段完成。
    void SegmentationTask::RunInference()
    {
        engine_.RunInference();
    }

    /// NMS 后还原矩形框，仅为保留的原始 anchor 计算实例 ROI 掩膜；options 来自本次调用，config_ 是初始化后固定的模型约定。
    void SegmentationTask::Postprocess(ImageView image, const VtOptions &options, FrameData &frame,
                                       int sample)
    {
        auto candidates = head_.Decode(engine_, config_, options.confidence, sample);
        SortCandidates(candidates);
        const auto kept = GreedyNms(candidates, options);
        for (const auto *item : kept)
            frame.objects.push_back(RestoreRectangle(*item, frame.geometry, image.width, image.height));
        if (!kept.empty())
            BuildMasks(kept, image.width, image.height, frame, sample);
    }

    // 只为保留的实例计算 coeff × prototype，并下载原图坐标下的 ROI 掩膜。
    /// 用 NMS 保留的原 anchor 查系数，与本图 prototype 相乘；放大并按原图框提取二值 ROI。
    void SegmentationTask::BuildMasks(const std::vector<const Candidate *> &kept, int w, int h,
                                      FrameData &frame, int sample)
    {
        auto pred = engine_.tensors[head_.index].Sample(sample);

        int count = static_cast<int>(kept.size()), ph = static_cast<int>(engine_.tensors[proto_].dims.d[2]),
            pw = static_cast<int>(engine_.tensors[proto_].dims.d[3]), area = pw * ph;
        anchors_.reserve(size_t(count) * sizeof(int));
        hostAnchors_.reserve(size_t(count) * sizeof(int));
        auto ai = static_cast<int *>(hostAnchors_.ptr);
        for (int i = 0; i < count; i++)
            ai[i] = kept[i]->anchor;
        require(size_t(count) * area * 4 <= 512ULL * 1024 * 1024,
                "Selected mask logits exceed 512 MiB; reduce max detections");
        check(cuMemcpyHtoDAsync(anchors_.ptr, ai, size_t(count) * sizeof(int), engine_.stream));
        logits_.reserve(size_t(count) * area * 4);
        auto proto = engine_.tensors[proto_].Sample(sample);
        void *args[] = {&pred,
                        &proto,
                        &anchors_.ptr,
                        &logits_.ptr,
                        &count,
                        &area,
                        &config_.mask_channels,
                        &head_.anchors,
                        &head_.features,
                        &config_.classes,
                        &config_.layout};
        engine_.Launch("mask_logits", count * area, args);
        size_t total = 0;
        // 掩膜按实例连续存储；每个对象通过 offset + ROI 描述自己的数据切片。
        // ceil 对应参考实现的半开区间裁剪，不能随意替换成 round。
        for (auto &o : frame.objects)
        {
            o.mask_x = std::clamp(static_cast<int>(std::ceil(o.cx - o.width / 2)), 0, w);
            o.mask_y = std::clamp(static_cast<int>(std::ceil(o.cy - o.height / 2)), 0, h);
            int x2 = std::clamp(static_cast<int>(std::ceil(o.cx + o.width / 2)), 0, w),
                y2 = std::clamp(static_cast<int>(std::ceil(o.cy + o.height / 2)), 0, h);
            o.mask_width = x2 - o.mask_x;
            o.mask_height = y2 - o.mask_y;
            o.mask_offset = static_cast<int>(total);
            total += size_t(o.mask_width) * o.mask_height;
        }
        require(total <= 256ULL * 1024 * 1024, "Selected masks exceed 256 MiB; reduce max detections");
        if (total)
        {
            mask_.reserve(total);
            hostMasks_.reserve(total);
            double maskGain = std::min(double(ph) / h, double(pw) / w), px = (pw - w * maskGain) / 2,
                   py = (ph - h * maskGain) / 2;
            int cropX = static_cast<int>(px), cropY = static_cast<int>(py),
                cropw = static_cast<int>(pw - px) - cropX, croph = static_cast<int>(ph - py) - cropY;
            require(cropw > 0 && croph > 0, "Image aspect ratio collapses the prototype mask crop");
            // prototype 空间去 padding，再双线性恢复到原图；logit > 0 等价于 sigmoid > .5。
            for (int i = 0; i < count; i++)
            {
                auto &o = frame.objects[i];
                CUdeviceptr src = logits_.ptr + size_t(i) * area * 4, dst = mask_.ptr + o.mask_offset;
                void *ma[] = {&src,           &dst,   &pw,    &ph,    &o.mask_x, &o.mask_y, &o.mask_width,
                              &o.mask_height, &cropX, &cropY, &cropw, &croph,    &w,        &h};
                engine_.Launch("mask_roi", o.mask_width * o.mask_height, ma);
            }
            check(cuMemcpyDtoHAsync(hostMasks_.ptr, mask_.ptr, total, engine_.stream));
            check(cuStreamSynchronize(engine_.stream));
            auto p = static_cast<uint8_t *>(hostMasks_.ptr);
            frame.masks.assign(p, p + total);
        }
    }

    /// 定义分割任务的标注顺序；消费已有结果并写入调用方输出缓冲，不重新运行模型。
    void SegmentationTask::GenerateImage(const RenderRequest &request)
    {
        // 绘图独立于 Detect，可以用旧 Prediction 重绘，无需重新推理。
        Canvas canvas(request); // 掩膜先混合到原图，再绘制边框和文字。
        if (request.options.version != 3)
            for (int i = 0; i < request.result.count; ++i)
                canvas.Mask(request.result.objects[i]);
        if (request.options.version == 2)
            return;
        for (int i = 0; i < request.result.count; ++i)
        {
            const auto &object = request.result.objects[i];
            canvas.Rectangle(object);
            canvas.ObjectLabel(object);
        }
    }

    /// 只有完成推理后才能导出当前活动 batch 的 FP32 输入/输出，供数值回归使用。
    void SegmentationTask::DumpTensors(const wchar_t *folder)
    {
        require(batch_.hasFrame, "Run inference before dumping tensors");
        engine_.DumpTensors(folder);
    }
} // namespace vision
