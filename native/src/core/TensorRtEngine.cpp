#include "TensorRtEngine.hpp"
#include "../../resources/resource.h"
#include <nvrtc.h>
#include <filesystem>
#include <fstream>

namespace vision
{
    namespace
    {
        // CUDA 源码嵌入统一 DLL；修改 .cu 后重新生成项目即可生效。
        std::string cudaSource()
        {
            HMODULE self{};
            require(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                       reinterpret_cast<LPCWSTR>(&cudaSource), &self) != 0,
                    "Cannot locate VisionNative module");
            auto resource = FindResourceW(self, MAKEINTRESOURCEW(IDR_VISION_CUDA), RT_RCDATA);
            require(resource != nullptr, "Embedded CUDA source not found");
            auto loaded = LoadResource(self, resource);
            auto bytes = loaded ? static_cast<const char *>(LockResource(loaded)) : nullptr;
            require(bytes != nullptr, "Cannot read embedded CUDA source");
            return std::string(bytes, SizeofResource(self, resource));
        }
    } // namespace

    // 每实例初始化时 NVRTC 编译一次，逐帧仅 launch；源码来自 DLL 内嵌的 .cu 原文。
    // 禁用 FMA 合并是现有数值基线的一部分，不应当作纯构建选项随意更改。
    void TensorRtEngine::CompileKernels()
    {
        int major{}, minor{};
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_.device));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_.device));
        std::string arch = "--gpu-architecture=compute_" + std::to_string(major) + std::to_string(minor);
        std::vector<const char *> options = {arch.c_str(), "--std=c++14", "--fmad=false",
                                             "--generate-line-info"};
#ifdef _DEBUG
        options.push_back("--device-debug");
#endif
        const auto source = cudaSource();
        const auto sourcePath = (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
                                 "cuda/vision_kernels.cu")
                                    .u8string();
        nvrtcProgram program{};
        require(nvrtcCreateProgram(&program, source.c_str(), sourcePath.c_str(), 0, nullptr, nullptr) ==
                    NVRTC_SUCCESS,
                "NVRTC program creation failed");
        auto code = nvrtcCompileProgram(program, static_cast<int>(options.size()), options.data());
        if (code != NVRTC_SUCCESS)
        {
            size_t size{};
            nvrtcGetProgramLogSize(program, &size);
            std::string log(size, '\0');
            nvrtcGetProgramLog(program, log.data());
            nvrtcDestroyProgram(&program);
            throw std::runtime_error(log);
        }
        size_t size{};
        nvrtcGetPTXSize(program, &size);
        std::string ptx(size, '\0');
        nvrtcGetPTX(program, ptx.data());
        nvrtcDestroyProgram(&program);
        check(cuModuleLoadData(&module_, ptx.data()));
    }

    /// 为一个任务创建独立执行上下文、stream 和 I/O 缓冲；实际 engine 形状是校验 JSON 契约的依据。
    void TensorRtEngine::Initialize(const wchar_t *path, const wchar_t *runtimePath, int device)
    {
        check(cuInit(0));
        check(cuDeviceGet(&device_.device, device));
        check(cuDevicePrimaryCtxRetain(&device_.context, device_.device));
        Current current(device_.context);
        library_ = LoadLibraryExW(runtimePath, nullptr,
                                  LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        require(library_ != nullptr,
                "Cannot load TensorRT runtime DLL; verify runtime and CUDA DLL search paths. Win32=" +
                    std::to_string(GetLastError()));
        using Factory = void *(*)(void *, int32_t);
        auto factory = reinterpret_cast<Factory>(GetProcAddress(library_, "createInferRuntime_INTERNAL"));
        require(factory != nullptr, "TensorRT runtime factory symbol missing");
        runtime_.reset(static_cast<nvinfer1::IRuntime *>(factory(&logger_, NV_TENSORRT_VERSION)));
        require(runtime_ != nullptr, "TensorRT runtime creation failed: " + logger_.error);
        std::ifstream file(std::filesystem::path(path), std::ios::binary | std::ios::ate);
        require(file.good(), "Cannot open engine");
        auto length = file.tellg();
        require(length > 0 && length < 2LL * 1024 * 1024 * 1024, "Invalid engine size");
        std::vector<char> bytes(static_cast<size_t>(length));
        file.seekg(0);
        file.read(bytes.data(), length);
        require(file.good(), "Engine read failed");
        // 文件必须是纯 TensorRT plan；部分 Ultralytics 直接导出的 .engine 带元数据前缀。
        // 本项目离线工具只写 plan 字节，模型说明单独写入 JSON。
        engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
        require(engine_ != nullptr,
                "Engine deserialization failed (GPU/runtime mismatch or non-pure plan): " + logger_.error);
        execution_.reset(engine_->createExecutionContext());
        require(execution_ != nullptr, "Execution context creation failed");
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        for (auto &event : events_)
            check(cuEventCreate(&event, CU_EVENT_DEFAULT));
        // 按 tensor name 绑定显存，不假定 TensorRT 枚举顺序等于 ONNX 输入输出顺序。
        const int count = engine_->getNbIOTensors();
        require(count >= 2 && count <= 3, "Unexpected tensor count");
        // 只允许第 0 维动态。H/W 固定使 Letterbox、prototype 及候选数契约保持明确。
        std::string inputName;
        nvinfer1::Dims inputShape{};
        for (int i = 0; i < count; ++i)
        {
            const auto name = engine_->getIOTensorName(i);
            if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
            {
                require(inputName.empty(), "Exactly one input required");
                inputName = name;
                inputIndex_ = i;
                inputShape = engine_->getTensorShape(name);
            }
        }
        require(!inputName.empty() && inputShape.nbDims == 4 && inputShape.d[1] == 3 && inputShape.d[2] > 0 &&
                    inputShape.d[3] > 0,
                "Expected [B,3,H,W], fixed H/W");
        if (inputShape.d[0] == -1)
        {
            require(engine_->getNbOptimizationProfiles() == 1, "Only one batch profile is supported");
            const auto minimum =
                engine_->getProfileShape(inputName.c_str(), 0, nvinfer1::OptProfileSelector::kMIN);
            const auto optimum =
                engine_->getProfileShape(inputName.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
            const auto maximum =
                engine_->getProfileShape(inputName.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
            require(minimum.nbDims == 4 && optimum.nbDims == 4 && maximum.nbDims == 4,
                    "Invalid batch profile rank");
            for (int axis = 1; axis < 4; ++axis)
                require(minimum.d[axis] == inputShape.d[axis] && optimum.d[axis] == inputShape.d[axis] &&
                            maximum.d[axis] == inputShape.d[axis],
                        "Only batch may change in profile");
            batchInfo_.min_batch = static_cast<int>(minimum.d[0]);
            batchInfo_.opt_batch = static_cast<int>(optimum.d[0]);
            batchInfo_.max_batch = static_cast<int>(maximum.d[0]);
            batchInfo_.dynamic_batch = 1;
            require(execution_->setOptimizationProfileAsync(0, stream), "Cannot select batch profile");
        }
        else
            batchInfo_.min_batch = batchInfo_.opt_batch = batchInfo_.max_batch =
                static_cast<int>(inputShape.d[0]);
        require(batchInfo_.min_batch >= 1 && batchInfo_.min_batch <= batchInfo_.opt_batch &&
                    batchInfo_.opt_batch <= batchInfo_.max_batch && batchInfo_.max_batch <= 64,
                "Batch range must satisfy 1 <= min <= opt <= max <= 64");
        inputShape.d[0] = batchInfo_.max_batch;
        if (batchInfo_.dynamic_batch)
            require(execution_->setInputShape(inputName.c_str(), inputShape), "Cannot set maximum batch");
        tensors.reserve(count);
        for (int i = 0; i < count; i++)
        {
            Tensor t;
            t.name = engine_->getIOTensorName(i);
            t.dims = execution_->getTensorShape(t.name.c_str());
            require(t.dims.nbDims >= 2 && t.dims.d[0] == batchInfo_.max_batch,
                    "Output must preserve input batch as its first dimension");
            require(engine_->getTensorDataType(t.name.c_str()) == nvinfer1::DataType::kFLOAT,
                    "Engine I/O must be FP32 (internal FP16 is supported)");
            require(engine_->getTensorFormat(t.name.c_str()) == nvinfer1::TensorFormat::kLINEAR,
                    "Engine I/O must use contiguous linear format");
            require(engine_->getTensorLocation(t.name.c_str()) == nvinfer1::TensorLocation::kDEVICE,
                    "Device I/O required");
            t.elements = 1;
            for (int d = 0; d < t.dims.nbDims; d++)
            {
                require(t.dims.d[d] > 0, "Output shape could not be resolved for batch");
                require(static_cast<uint64_t>(t.dims.d[d]) <= (128ULL * 1024 * 1024) / t.elements,
                        "Tensor exceeds memory limit");
                t.elements *= t.dims.d[d];
            }
            require(t.elements < 128ULL * 1024 * 1024, "Tensor exceeds memory limit");
            t.data.reserve(t.elements * sizeof(float));
            require(execution_->setTensorAddress(t.name.c_str(), reinterpret_cast<void *>(t.data.ptr)),
                    "Cannot set tensor address");
            t.input = engine_->getTensorIOMode(t.name.c_str()) == nvinfer1::TensorIOMode::kINPUT;
            tensors.push_back(std::move(t));
        }
        activeBatch_ = batchInfo_.max_batch;
        SetBatchSize(batchInfo_.min_batch);
        CompileKernels();
    }

    /// 只修改活动 B 和张量元素数；复用 max batch 容量，不在每批重新分配显存。
    void TensorRtEngine::SetBatchSize(int count)
    {
        require(count >= batchInfo_.min_batch && count <= batchInfo_.max_batch,
                "Batch is outside engine profile");
        if (count == activeBatch_)
            return;
        // 形状解析失败后不能把旧 active 值当作 context 的真实状态；下次调用强制重设。
        activeBatch_ = -1;
        auto shape = tensors[inputIndex_].dims;
        shape.d[0] = count;
        require(batchInfo_.dynamic_batch &&
                    execution_->setInputShape(tensors[inputIndex_].name.c_str(), shape),
                "Cannot set runtime batch; static engine requires its fixed batch");
        // 先核验所有输出再提交当前形状，避免部分更新。地址不变，容量已经按 max 分配。
        std::vector<nvinfer1::Dims> shapes;
        for (const auto &tensor : tensors)
        {
            const auto actual = execution_->getTensorShape(tensor.name.c_str());
            require(actual.nbDims == tensor.dims.nbDims && actual.d[0] == count,
                    "Runtime output batch mismatch");
            for (int axis = 1; axis < actual.nbDims; ++axis)
                require(actual.d[axis] == tensor.dims.d[axis], "Non-batch tensor dimension changed");
            shapes.push_back(actual);
        }
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            auto &tensor = tensors[i];
            tensor.elements = tensor.elements / size_t(tensor.dims.d[0]) * size_t(count);
            tensor.dims = shapes[i];
        }
        activeBatch_ = count;
    }

    // 析构可发生在另一线程：先压入 context，等待 stream，再逆依赖释放执行器/显存/模块。
    // 当前 context 的最终引用由 DeviceContext 成员在最后释放。析构不向 C ABI 抛异常。
    void TensorRtEngine::Cleanup() noexcept
    {
        if (!device_.context)
            return;
        cuCtxPushCurrent(device_.context);
        if (stream)
            cuStreamSynchronize(stream);
        execution_.reset();
        engine_.reset();
        runtime_.reset();
        tensors.clear();
        for (auto &event : events_)
            if (event)
                cuEventDestroy(event);
        if (module_)
            cuModuleUnload(module_);
        if (stream)
            cuStreamDestroy(stream);
        if (library_)
            FreeLibrary(library_);
        CUcontext popped{};
        cuCtxPopCurrent(&popped);
    }

    /// 查找唯一输入并核验 NCHW/固定分辨率，返回 tensors 下标，不依赖 tensor 名称。
    int TensorRtEngine::Input(int width, int height) const
    {
        int found = -1;
        for (size_t i = 0; i < tensors.size(); ++i)
            if (tensors[i].input)
            {
                require(found < 0, "One input required");
                found = static_cast<int>(i);
            }
        require(found >= 0, "Missing model input");
        const auto &dims = tensors[found].dims;
        require(dims.nbDims == 4 && dims.d[0] == activeBatch_ && dims.d[1] == 3 && dims.d[2] == height &&
                    dims.d[3] == width,
                "Input shape disagrees with contract");
        return found;
    }

    /// 以 rank 区分分类、raw head 和 prototype；缺失或存在歧义时拒绝加载。
    int TensorRtEngine::Output(int rank) const
    {
        int found = -1;
        for (size_t i = 0; i < tensors.size(); ++i)
            if (!tensors[i].input && tensors[i].dims.nbDims == rank)
            {
                require(found < 0, "Ambiguous model output");
                found = static_cast<int>(i);
            }
        require(found >= 0, "Missing model output");
        return found;
    }

    // args 是各参数地址的数组（含设备地址变量），顺序必须逐项对应 .cu 的函数签名。
    void TensorRtEngine::Launch(const char *kernel, int count, void **args)
    {
        if (count <= 0)
            return;
        CUfunction function{};
        check(cuModuleGetFunction(&function, module_, kernel));
        check(cuLaunchKernel(function, (count + 255) / 256, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    }

    /// 在当前 stream 提交一次异步 TensorRT 执行，并记录推理结束事件；调用方负责同步。
    void TensorRtEngine::RunInference()
    {
        // 先调用再读取 logger：函数实参求值顺序不保证先 enqueue，直接拼接可能遗漏本次错误。
        const bool submitted = execution_->enqueueV3(stream);
        require(submitted, "TensorRT enqueue failed: " + logger_.error);
        Mark(2);
    }

    /// 等待本 stream 完成，返回整批 GPU 前处理（含 H2D）和推理毫秒数；不是单图延迟。
    std::array<float, 2> TensorRtEngine::Timings()
    {
        check(cuStreamSynchronize(stream));
        std::array<float, 2> times{};
        check(cuEventElapsedTime(&times[0], events_[0], events_[1]));
        check(cuEventElapsedTime(&times[1], events_[1], events_[2]));
        return times;
    }

    /// 把当前活动形状的 FP32 张量保存为 f32 + txt，用于独立数值验证；不导出多余容量。
    void TensorRtEngine::DumpTensors(const wchar_t *folder)
    {
        Current current(Context());
        std::filesystem::path dir(folder);
        std::filesystem::create_directories(dir);
        for (size_t i = 0; i < tensors.size(); i++)
        {
            auto &t = tensors[i];
            std::vector<float> data(t.elements);
            check(cuMemcpyDtoH(data.data(), t.data.ptr, t.elements * 4));
            std::ofstream out(dir / ("tensor-" + std::to_string(i) + ".f32"), std::ios::binary);
            out.write(reinterpret_cast<char *>(data.data()), data.size() * 4);
            require(out.good(), "Tensor dump write failed");
            std::ofstream meta(dir / ("tensor-" + std::to_string(i) + ".txt"));
            meta << t.name << '\n';
            for (int d = 0; d < t.dims.nbDims; d++)
                meta << t.dims.d[d] << ' ';
        }
    }
} // namespace vision
