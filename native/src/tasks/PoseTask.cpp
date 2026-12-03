#include "PoseTask.hpp"

namespace vision
{
    /// 构造关键点任务并立即初始化；engine 和专用缓冲区归本实例所有。
    PoseTask::PoseTask(const wchar_t *path, const wchar_t *runtimePath, VtConfig config) : config_(config)
    {
        Initialize(path, runtimePath);
    }

    /// 加载纯 TensorRT plan，并检查关键点输出契约（主要特征数：4+类别数+关键点数×维数）。
    void PoseTask::Initialize(const wchar_t *path, const wchar_t *runtimePath)
    {
        // 加载 engine 后，由本任务验证输入、输出张量的实际形状。
        require(config_.task == 3, "Wrong task configuration");
        engine_.Initialize(path, runtimePath, config_.device);
        Current current(engine_.Context());
        input_ = engine_.Input(config_.width, config_.height);
        require(engine_.tensors.size() == 2, "Unexpected tensor count");
        head_.Initialize(engine_, config_, 4 + config_.classes + config_.keypoints * config_.keypoint_dims);
    }

    /// 单图兼容入口；复用 DetectBatch 后取第 0 项，返回内存仍由本实例拥有。
    VtResult PoseTask::Detect(ImageView image, const VtOptions &options)
    {
        // 原单图接口复用批量入口；固定 B>1 的 engine 会明确拒绝单图，不能悄悄串行推理。
        return DetectBatch(&image, 1, options).items[0];
    }

    /// 执行入口：校验参数 → 设置 B → 逐图前处理 → 整批一次 TensorRT → 逐图后处理。
    /// 返回的是借用 batch_ 的视图；调用方必须在下一次推理/销毁前复制。
    VtBatchResult PoseTask::DetectBatch(const ImageView *images, int count, const VtOptions &options)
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
    void PoseTask::Preprocess(ImageView image, FrameData &frame, int sample)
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
    void PoseTask::RunInference()
    {
        engine_.RunInference();
    }

    /// NMS 后分别还原框和关键点，点坐标存入本图独立容器；options 来自本次调用，config_ 是初始化后固定的模型约定。
    void PoseTask::Postprocess(ImageView image, const VtOptions &options, FrameData &frame, int sample)
    {
        auto candidates = head_.Decode(engine_, config_, options.confidence, sample);
        SortCandidates(candidates);
        const auto kept = GreedyNms(candidates, options);

        for (const auto *item : kept)
        {
            auto object = RestoreRectangle(*item, frame.geometry, image.width, image.height);
            object.point_offset = static_cast<int>(frame.points.size());
            object.point_count = config_.keypoints;
            // extra 按 [x,y] 或 [x,y,confidence] 排列；坐标还原与框使用相同 gain/pad。
            const auto &g = frame.geometry;
            for (int k = 0; k < config_.keypoints; ++k)
            {
                const float *point = item->extra.data() + k * config_.keypoint_dims;
                frame.points.push_back({std::clamp((point[0] - g.left) / g.scaleX, 0.f, float(image.width)),
                                        std::clamp((point[1] - g.top) / g.scaleY, 0.f, float(image.height)),
                                        config_.keypoint_dims == 3 ? point[2] : 1.f});
            }
            frame.objects.push_back(object);
        }
    }

    /// 定义关键点任务的标注顺序；消费已有结果并写入调用方输出缓冲，不重新运行模型。
    void PoseTask::GenerateImage(const RenderRequest &request)
    {
        // 绘图独立于 Detect，可以用旧 Prediction 重绘，无需重新推理。
        Canvas canvas(request);
        for (int i = 0; i < request.result.count; ++i)
        {
            const auto &object = request.result.objects[i];
            canvas.Rectangle(object);
            canvas.ObjectLabel(object);
            for (int j = 0; j < request.edgeCount; ++j)
            {
                const auto edge = request.edges[j];
                if (edge.from < object.point_count && edge.to < object.point_count)
                    canvas.Bone(request.result.points[object.point_offset + edge.from],
                                request.result.points[object.point_offset + edge.to], object.class_id);
            }
            for (int j = 0; j < object.point_count; ++j)
                canvas.Keypoint(request.result.points[object.point_offset + j], object.class_id);
        }
    }

    /// 只有完成推理后才能导出当前活动 batch 的 FP32 输入/输出，供数值回归使用。
    void PoseTask::DumpTensors(const wchar_t *folder)
    {
        require(batch_.hasFrame, "Run inference before dumping tensors");
        engine_.DumpTensors(folder);
    }
} // namespace vision
