#pragma once
#include "../core/TaskData.hpp"
#include "../rendering/Canvas.hpp"

namespace vision
{
    // 纯接口仅用于统一 DLL 分派；完整算法步骤位于具体任务类。
    class YoloTask
    {
    public:
        virtual ~YoloTask() = default;
        /// 同步单图入口；返回指针借用任务内存，固定 B>1 的模型不能经此入口调用。
        virtual VtResult Detect(ImageView image, const VtOptions &options) = 0;
        /// 逐图结果顺序与输入相同；每批只运行一次 TensorRT，输出在下次推理/销毁前有效。
        virtual VtBatchResult DetectBatch(const ImageView *images, int count, const VtOptions &options) = 0;
        /// 返回从 engine 读取的实际批量范围，供 SDK 与 JSON 二次核验。
        virtual VtBatchInfo BatchInfo() const = 0;
        /// 使用给定结果绘制原尺寸 BGR24 标注图，不依赖上一次推理缓存。
        virtual void GenerateImage(const RenderRequest &request) = 0;
        /// 调试入口：保存最近成功推理的张量，文件用于数值回归而非模型部署。
        virtual void DumpTensors(const wchar_t *folder) = 0;
    };
} // namespace vision
