#include "ClassificationTask.hpp"

namespace vision
{
    /// 构造分类任务并立即初始化；engine 和专用缓冲区归本实例所有。
    ClassificationTask::ClassificationTask(const wchar_t *path, const wchar_t *runtimePath, VtConfig config)
        : config_(config)
    {
        Initialize(path, runtimePath);
    }

    /// 加载纯 TensorRT plan，并检查分类输出契约（主要特征数：类别数）。
    void ClassificationTask::Initialize(const wchar_t *path, const wchar_t *runtimePath)
    {
        // 加载 engine 后，由本任务验证输入、输出张量的实际形状。
        require(config_.task == 1, "Wrong task configuration");
        engine_.Initialize(path, runtimePath, config_.device);
        Current current(engine_.Context());
        input_ = engine_.Input(config_.width, config_.height);
        require(engine_.tensors.size() == 2, "Unexpected tensor count");
        head_ = engine_.Output(2);
        const auto dims = engine_.tensors[head_].dims;
        require(dims.d[0] == engine_.BatchSize() && dims.d[1] == config_.classes && config_.layout == 2,
                "Classification contract mismatch");
    }

    /// 单图兼容入口；复用 DetectBatch 后取第 0 项，返回内存仍由本实例拥有。
    VtResult ClassificationTask::Detect(ImageView image, const VtOptions &options)
    {
        // 原单图接口复用批量入口；固定 B>1 的 engine 会明确拒绝单图，不能悄悄串行推理。
        return DetectBatch(&image, 1, options).items[0];
    }

    /// 执行入口：校验参数 → 设置 B → 逐图前处理 → 整批一次 TensorRT → 逐图后处理。
    /// 返回的是借用 batch_ 的视图；调用方必须在下一次推理/销毁前复制。
    VtBatchResult ClassificationTask::DetectBatch(const ImageView *images, int count,
                                                  const VtOptions &options)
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
    void ClassificationTask::Preprocess(ImageView image, FrameData &frame, int sample)
    {
        // 分类使用短边缩放 + 中心裁剪，不能沿用检测的 Letterbox。
        auto &g = frame.geometry;
        g = {};
        double gain = std::max(double(config_.width) / image.width, double(config_.height) / image.height);
        g.resizedWidth = static_cast<int>(std::floor(image.width * gain));
        g.resizedHeight = static_cast<int>(std::floor(image.height * gain));
        g.cropX = static_cast<int>(std::nearbyint((g.resizedWidth - config_.width) / 2.));
        g.cropY = static_cast<int>(std::nearbyint((g.resizedHeight - config_.height) / 2.));
        ClassificationCoefficients(image.width, image.height, g);
        frame.Upload(image, engine_, sample == 0);
        require(size_t(config_.width) * image.height * 3 <= 256ULL * 1024 * 1024,
                "Classification resize exceeds scratch memory limit");
        classScratch_.reserve(size_t(config_.width) * image.height * 3);
        int packedStride = image.width * 3;
        auto input = engine_.tensors[input_].Sample(sample);
        // 两次三角滤波的 22 位定点权重和 uint8 中间舍入与 PIL 双线性抗锯齿一致。
        void *horizontal[] = {&frame.image.ptr, &classScratch_.ptr, &coeffX_.ptr,  &stepX_,
                              &image.height,    &packedStride,      &config_.width};
        engine_.Launch("classify_horizontal", config_.width * image.height, horizontal);
        void *vertical[] = {&classScratch_.ptr, &input,         &coeffY_.ptr, &stepY_,
                            &config_.width,     &config_.height};
        engine_.Launch("classify_vertical", config_.width * config_.height, vertical);
        engine_.Mark(1);
    }

    /// 沿同一 CUDA stream 提交一次完整 batch，依赖此前前处理；同步及输出读取在后处理/计时阶段完成。
    void ClassificationTask::RunInference()
    {
        engine_.RunInference();
    }

    /// 下载每类概率，按阈值筛选并排序取 Top-K，不执行 NMS 或再次 softmax；options 来自本次调用，config_ 是初始化后固定的模型约定。
    void ClassificationTask::Postprocess(ImageView image, const VtOptions &options, FrameData &frame,
                                         int sample)
    {
        (void)image;
        auto pred = engine_.tensors[head_].Sample(sample);
        hostRows_.reserve(size_t(config_.classes) * 4);
        check(cuMemcpyDtoHAsync(hostRows_.ptr, pred, size_t(config_.classes) * 4, engine_.stream));
        check(cuStreamSynchronize(engine_.stream));
        std::vector<Candidate> candidates;
        const auto *scores = static_cast<const float *>(hostRows_.ptr);
        for (int c = 0; c < config_.classes; ++c)
            if (std::isfinite(scores[c]) && scores[c] >= options.confidence)
            {
                Candidate item;
                item.cls = c;
                item.score = scores[c];
                candidates.push_back(item);
            }
        // 输出已是类别概率，不重复 softmax，不对分类结果做 NMS。
        SortCandidates(candidates);
        for (size_t i = 0; i < std::min(candidates.size(), size_t(options.max_detections)); ++i)
            frame.objects.push_back(Identity(candidates[i]));
    }

    /// 生成横/纵向抗锯齿三角滤波权重，按 22 位定点量化后上传；与 GPU 两阶段采样成对使用。
    void ClassificationTask::ClassificationCoefficients(int w, int h, const Geometry &g)
    {
        if (w == coeffWidth_ && h == coeffHeight_)
            return;
        // 前一张可能仍在使用系数；原图尺寸变化时，更新共享系数前先同步。
        check(cuStreamSynchronize(engine_.stream));
        auto table = [](int input, int resized, int output, int crop, int &step)
        {
            // 每行系数布局：[源起点, 样本数, weight0, weight1, ...]。
            // 缩小时扩大三角核支持域，归一化后量化到 22 位，与 PIL 抗锯齿路径一致。
            double scale = double(input) / resized, filter = std::max(1., scale);
            step = static_cast<int>(std::ceil(filter)) * 2 + 3;
            std::vector<int> data(size_t(output) * step, 0);
            for (int i = 0; i < output; i++)
            {
                double center = (i + crop + .5) * scale;
                int begin = std::max(0, static_cast<int>(center - filter + .5)),
                    end = std::min(input, static_cast<int>(center + filter + .5));
                double sum = 0;
                for (int j = begin; j < end; j++)
                    sum += std::max(0., 1 - std::abs((j - center + .5) / filter));
                int *row = data.data() + size_t(i) * step;
                row[0] = begin;
                row[1] = end - begin;
                for (int j = begin; j < end; j++)
                    row[2 + j - begin] = static_cast<int>(
                        std::max(0., 1 - std::abs((j - center + .5) / filter)) / sum * (1 << 22) + .5);
            }
            return data;
        };
        auto x = table(w, g.resizedWidth, config_.width, g.cropX, stepX_),
             y = table(h, g.resizedHeight, config_.height, g.cropY, stepY_);
        coeffX_.reserve(x.size() * 4);
        coeffY_.reserve(y.size() * 4);
        check(cuMemcpyHtoD(coeffX_.ptr, x.data(), x.size() * 4));
        check(cuMemcpyHtoD(coeffY_.ptr, y.data(), y.size() * 4));
        coeffWidth_ = w;
        coeffHeight_ = h;
    }

    /// 定义分类任务的标注顺序；消费已有结果并写入调用方输出缓冲，不重新运行模型。
    void ClassificationTask::GenerateImage(const RenderRequest &request)
    {
        // 绘图独立于 Detect，可以用旧 Prediction 重绘，无需重新推理。
        Canvas canvas(request);
        for (int i = 0; i < request.result.count; ++i)
            canvas.ClassificationLabel(request.result.objects[i], i);
    }

    /// 只有完成推理后才能导出当前活动 batch 的 FP32 输入/输出，供数值回归使用。
    void ClassificationTask::DumpTensors(const wchar_t *folder)
    {
        require(batch_.hasFrame, "Run inference before dumping tensors");
        engine_.DumpTensors(folder);
    }
} // namespace vision
