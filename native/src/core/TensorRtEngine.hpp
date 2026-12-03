#pragma once
#include "CudaResources.hpp"
#include "vision_api.h"
#include <NvInferRuntime.h>
#include <mutex>

namespace vision
{
    struct Logger : nvinfer1::ILogger
    {
        std::string error;
        std::mutex mutex;

        void log(Severity s, const char *message) noexcept override
        {
            if (s <= Severity::kERROR)
                try
                {
                    std::lock_guard<std::mutex> l(mutex);
                    error = message;
                }
                catch (...)
                {
                }
        }
    };

    // 当前活动形状张量；elements 随 B 改变，data.capacity 保留最大 B 的分配容量。
    struct Tensor
    {
        std::string name;
        nvinfer1::Dims dims{};
        size_t elements{};
        Buffer data;
        bool input{};

        // batch-major 的第 sample 张数据。I/O 都是连续 FP32，其他轴不随 batch 改变。
        CUdeviceptr Sample(int sample) const
        {
            require(sample >= 0 && sample < dims.d[0], "Tensor sample index out of range");
            return data.ptr + size_t(sample) * (elements / size_t(dims.d[0])) * sizeof(float);
        }
    };

    // 只管理运行时、张量、CUDA 流与 kernel；没有任务分支、NMS 或坐标还原。
    class TensorRtEngine
    {
        DeviceContext device_; // 最先声明、最后析构，保证显存先释放。
        Logger logger_;
        HMODULE library_{};
        std::unique_ptr<nvinfer1::IRuntime> runtime_;
        std::unique_ptr<nvinfer1::ICudaEngine> engine_;
        std::unique_ptr<nvinfer1::IExecutionContext> execution_;
        CUmodule module_{};
        std::array<CUevent, 3> events_{};
        VtBatchInfo batchInfo_{sizeof(VtBatchInfo), 1, 1, 1, 1, 0};
        int activeBatch_{};
        int inputIndex_{-1};
        void CompileKernels();
        void Cleanup() noexcept;

    public:
        CUstream stream{};
        std::vector<Tensor> tensors;
        TensorRtEngine() = default;

        ~TensorRtEngine()
        {
            Cleanup();
        }

        TensorRtEngine(const TensorRtEngine &) = delete;
        TensorRtEngine &operator=(const TensorRtEngine &) = delete;
        /// path 是 plan，runtimePath 是 TensorRT DLL；device 是零基 CUDA 设备号。失败由 RAII 清理。
        void Initialize(const wchar_t *path, const wchar_t *runtimePath, int device);

        const VtBatchInfo &BatchInfo() const
        {
            return batchInfo_;
        }

        int BatchSize() const
        {
            return activeBatch_;
        }

        // 切换运行时 batch，在同一 profile 范围内生效；显存按最大 batch 一次分配。
        void SetBatchSize(int count);

        CUcontext Context() const
        {
            return device_.context;
        }

        /// 输入宽高单位像素，验证固定 C/H/W；返回张量索引而非显存地址。
        int Input(int width, int height) const;
        /// 查找唯一指定秩的输出（如 prototype 秩 4），歧义必须失败。
        int Output(int rank) const;
        /// count 是工作项数；args 借用宿主参数地址，仅在本次 cuLaunchKernel 调用时读取。
        void Launch(const char *kernel, int count, void **args);

        // 0=H2D 开始，1=前处理结束，2=enqueueV3 后；事件都在本实例 stream 上。
        void Mark(int stage)
        {
            check(cuEventRecord(events_.at(stage), stream));
        }

        /// 在当前 stream 提交一次 enqueueV3；提交成功不代表 GPU 已执行完毕。
        void RunInference();
        /// 同步 stream 后返回 [前处理, TensorRT] 毫秒；前处理含本批 H2D。
        std::array<float, 2> Timings();
        /// 诊断导出活动形状的数据，不参与正常推理计时或生产保存。
        void DumpTensors(const wchar_t *folder);
    };
} // namespace vision
