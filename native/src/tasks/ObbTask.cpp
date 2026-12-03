#include "ObbTask.hpp"

namespace vision
{
    /// 构造旋转框任务并立即初始化；engine 和专用缓冲区归本实例所有。
    ObbTask::ObbTask(const wchar_t *path, const wchar_t *runtimePath, VtConfig config) : config_(config)
    {
        Initialize(path, runtimePath);
    }

    /// 加载纯 TensorRT plan，并检查旋转框输出契约（主要特征数：4+类别数+角度）。
    void ObbTask::Initialize(const wchar_t *path, const wchar_t *runtimePath)
    {
        // 加载 engine 后，由本任务验证输入、输出张量的实际形状。
        require(config_.task == 4, "Wrong task configuration");
        engine_.Initialize(path, runtimePath, config_.device);
        Current current(engine_.Context());
        input_ = engine_.Input(config_.width, config_.height);
        require(engine_.tensors.size() == 2, "Unexpected tensor count");
        head_.Initialize(engine_, config_, 4 + config_.classes + 1);
    }

    /// 单图兼容入口；复用 DetectBatch 后取第 0 项，返回内存仍由本实例拥有。
    VtResult ObbTask::Detect(ImageView image, const VtOptions &options)
    {
        // 原单图接口复用批量入口；固定 B>1 的 engine 会明确拒绝单图，不能悄悄串行推理。
        return DetectBatch(&image, 1, options).items[0];
    }

    /// 执行入口：校验参数 → 设置 B → 逐图前处理 → 整批一次 TensorRT → 逐图后处理。
    /// 返回的是借用 batch_ 的视图；调用方必须在下一次推理/销毁前复制。
    VtBatchResult ObbTask::DetectBatch(const ImageView *images, int count, const VtOptions &options)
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
    void ObbTask::Preprocess(ImageView image, FrameData &frame, int sample)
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
    void ObbTask::RunInference()
    {
        engine_.RunInference();
    }

    /// 使用 ProbIoU fast-NMS，规范化角度并将中心/宽高还原到原图；options 来自本次调用，config_ 是初始化后固定的模型约定。
    void ObbTask::Postprocess(ImageView image, const VtOptions &options, FrameData &frame, int sample)
    {
        auto candidates = head_.Decode(engine_, config_, options.confidence, sample);
        for (auto &item : candidates)
            item.angle = item.extra[0];
        SortCandidates(candidates);
        // ProbIoU fast-NMS 与所有更高分候选比较，包括已被抑制的候选。
        // 不能换成轴对齐框的 greedy NMS，否则重叠旋转框会产生不同结果。
        for (size_t i = 0; i < candidates.size(); ++i)
        {
            const auto &item = candidates[i];
            bool suppressed = false;
            for (size_t j = 0; j < i; ++j)
                if ((options.class_agnostic || item.cls == candidates[j].cls) &&
                    ProbIoU(item, candidates[j]) >= options.iou)
                {
                    suppressed = true;
                    break;
                }
            if (suppressed)
                continue;
            auto object = RestoreRectangle(item, frame.geometry, image.width, image.height, false);
            object.angle = item.angle;
            // 不裁剪旋转框中心/宽高；规范到长边为 width、角度为 [0,π)。
            if (object.height > object.width)
            {
                std::swap(object.height, object.width);
                object.angle += 1.57079632679f;
            }
            object.angle = std::fmod(object.angle, 3.14159265359f);
            if (object.angle < 0)
                object.angle += 3.14159265359f;
            frame.objects.push_back(object);
            if (frame.objects.size() >= size_t(options.max_detections))
                break;
        }
    }

    /// 将旋转矩形视为二维高斯，返回概率重叠相似度；此指标用于 OBB 的 fast-NMS。
    float ObbTask::ProbIoU(const Candidate &p, const Candidate &q)
    {
        // 用矩形对应的二维高斯协方差近似重叠：w²/12、h²/12 经角度旋转。
        // 下方 Bhattacharyya 距离转为相似度；epsilon 防止退化框除零/对数无效。
        auto cov = [](const Candidate &b)
        {
            double w = b.box[2] * b.box[2] / 12., h = b.box[3] * b.box[3] / 12., c = std::cos(b.angle),
                   s = std::sin(b.angle);
            return std::array<double, 3>{w * c * c + h * s * s, w * s * s + h * c * c, (w - h) * c * s};
        };
        auto a = cov(p), b = cov(q);
        double dx = p.box[0] - q.box[0], dy = p.box[1] - q.box[1];
        double den = (a[0] + b[0]) * (a[1] + b[1]) - std::pow(a[2] + b[2], 2) + 1e-7;
        double t1 = ((a[0] + b[0]) * dy * dy + (a[1] + b[1]) * dx * dx) / den * .25,
               t2 = -(a[2] + b[2]) * dx * dy / den * .5;
        double det1 = std::max(0., a[0] * a[1] - a[2] * a[2]), det2 = std::max(0., b[0] * b[1] - b[2] * b[2]);
        double t3 = std::log(den / (4 * std::sqrt(det1 * det2) + 1e-7) + 1e-7) * .5;
        return static_cast<float>(1 - std::sqrt(1 - std::exp(-std::clamp(t1 + t2 + t3, 1e-7, 100.)) + 1e-7));
    }

    /// 定义旋转框任务的标注顺序；消费已有结果并写入调用方输出缓冲，不重新运行模型。
    void ObbTask::GenerateImage(const RenderRequest &request)
    {
        // 绘图独立于 Detect，可以用旧 Prediction 重绘，无需重新推理。
        Canvas canvas(request);
        for (int i = 0; i < request.result.count; ++i)
        {
            const auto &object = request.result.objects[i];
            std::array<std::array<float, 2>, 4> corners{};
            int index = 0;
            for (const auto sign : std::array<std::array<int, 2>, 4>{{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}})
            {
                const float x = sign[0] * object.width / 2, y = sign[1] * object.height / 2;
                corners[index++] = {object.cx + x * std::cos(object.angle) - y * std::sin(object.angle),
                                    object.cy + x * std::sin(object.angle) + y * std::cos(object.angle)};
            }
            canvas.Polygon(corners, object.class_id);
            canvas.ObjectLabel(object);
        }
    }

    /// 只有完成推理后才能导出当前活动 batch 的 FP32 输入/输出，供数值回归使用。
    void ObbTask::DumpTensors(const wchar_t *folder)
    {
        require(batch_.hasFrame, "Run inference before dumping tensors");
        engine_.DumpTensors(folder);
    }
} // namespace vision
