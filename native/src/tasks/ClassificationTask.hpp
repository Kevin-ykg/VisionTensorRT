// 分类：输入采用中心裁剪，输出 [1,类别数] 已经是概率。
// Top-K 使用 MaxDetections；IoU 参数不参与本任务。抗锯齿系数按原图尺寸缓存。
#pragma once
#include "YoloTask.hpp"

namespace vision
{
    // 从 Detect 进入可逐步调试整个分类任务；成员缓冲区属于这一模型实例。
    class ClassificationTask final : public YoloTask
    {
        TensorRtEngine engine_; // 早于 GPU 缓冲区声明，确保最后析构。
        VtConfig config_;       // 初始化后不变的模型契约；每次 Detect 的阈值由 options 传入。
        BatchData batch_;       // 每张图独立几何/结果，最大 batch 范围内按需复用。
        int input_{};
        int head_{};
        Buffer classScratch_, coeffX_, coeffY_;
        HostBuffer hostRows_;
        int coeffWidth_{}, coeffHeight_{}, stepX_{}, stepY_{};
        RenderRuntime renderer_;
        // 反序列化 engine，并由本任务核验 I/O 数量、布局及特征数。
        void Initialize(const wchar_t *path, const wchar_t *runtimePath);
        // 接收原图 BGR24；输出到 engine 输入显存，记录前处理结束事件。
        void Preprocess(ImageView image, FrameData &frame, int sample);
        // 仅提交 TensorRT；在同一 CUDA stream 中自然依赖前处理完成。
        void RunInference();
        // 原始输出 → 本任务结果。返回前同步；坐标以原图像素为单位。
        void Postprocess(ImageView image, const VtOptions &options, FrameData &frame, int sample);
        void ClassificationCoefficients(int width, int height, const Geometry &geometry);

    public:
        ClassificationTask(const wchar_t *path, const wchar_t *runtimePath, VtConfig config);
        // 返回借用 batch_ 的指针；直接 C++ 调用者须串行使用并及时复制。
        VtResult Detect(ImageView image, const VtOptions &options) override;
        // 输入逐图借用，输出按相同顺序返回；每批只运行一次 TensorRT。
        VtBatchResult DetectBatch(const ImageView *images, int count, const VtOptions &options) override;

        // 返回 engine 的真实 batch profile，不从 JSON 推测范围。
        VtBatchInfo BatchInfo() const override
        {
            return engine_.BatchInfo();
        }

        // 调用前须 ValidateRenderRequest；直接 C++ 调用也应遵守 C ABI 的缓冲区约定。
        void GenerateImage(const RenderRequest &request) override;
        // 导出最近成功推理的活动张量；不包含最大分配容量中的未使用部分。
        void DumpTensors(const wchar_t *folder) override;
    };
} // namespace vision
