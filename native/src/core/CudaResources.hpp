#pragma once
#include <Windows.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vision
{
    /// 内部前置条件失败时抛标准异常；统一导出边界负责转换错误码。
    inline void require(bool ok, const std::string &message)
    {
        if (!ok)
            throw std::runtime_error(message);
    }

    /// 检查 CUDA Driver API 状态并保留驱动错误文本，成功时不做额外同步。
    inline void check(CUresult code)
    {
        if (code != CUDA_SUCCESS)
        {
            const char *message = nullptr;
            cuGetErrorString(code, &message);
            throw std::runtime_error(message ? message : "CUDA driver failure");
        }
    }

    // SDK 调用可来自不同线程；只在当前调用期间压入模型的 CUDA 上下文。
    struct Current
    {
        explicit Current(CUcontext context)
        {
            check(cuCtxPushCurrent(context));
        }

        ~Current()
        {
            CUcontext previous{};
            cuCtxPopCurrent(&previous);
        }

        Current(const Current &) = delete;
        Current &operator=(const Current &) = delete;
    };

    // 异常路径也必须等待异步拷贝结束，才能复用或释放宿主缓冲区。
    struct SynchronizeOnExit
    {
        CUstream stream;

        ~SynchronizeOnExit()
        {
            if (stream)
                cuStreamSynchronize(stream);
        }
    };

    // Retain/Release 成对管理设备 primary context；不要销毁其他库共享的 CUDA 上下文。
    struct DeviceContext
    {
        CUdevice device{};
        CUcontext context{};

        ~DeviceContext()
        {
            if (context)
                cuDevicePrimaryCtxRelease(device);
        }
    };

    // 分配时记录所属上下文，允许 Dispose 在另一线程释放。所有缓冲区早于引擎析构。
    struct Buffer
    {
        CUdeviceptr ptr{};
        // capacity 单位字节，不是 float 元素数；reserve 不隐式同步或保留旧内容。
        size_t capacity{};
        CUcontext owner{};
        Buffer() = default;
        Buffer(const Buffer &) = delete;
        Buffer &operator=(const Buffer &) = delete;

        Buffer(Buffer &&other) noexcept : ptr(other.ptr), capacity(other.capacity), owner(other.owner)
        {
            other.ptr = 0;
            other.capacity = 0;
        }

        /// 容量不足时先分配再释放；不复制旧内容，调用方应保证旧缓冲已不被异步任务使用。
        void reserve(size_t bytes)
        {
            if (bytes <= capacity)
                return;
            CUdeviceptr next{};
            check(cuCtxGetCurrent(&owner));
            check(cuMemAlloc(&next, bytes));
            if (ptr)
                cuMemFree(ptr);
            ptr = next;
            capacity = bytes;
        }

        ~Buffer()
        {
            if (ptr)
            {
                cuCtxPushCurrent(owner);
                cuMemFree(ptr);
                CUcontext popped{};
                cuCtxPopCurrent(&popped);
            }
        }
    };

    // CUDA 固定页主机内存用于异步拷贝；容量只增不减，避免每帧分配。
    struct HostBuffer
    {
        void *ptr{};
        size_t capacity{};
        CUcontext owner{};
        HostBuffer() = default;
        HostBuffer(const HostBuffer &) = delete;
        HostBuffer &operator=(const HostBuffer &) = delete;

        /// 容量不足时先分配再释放；不复制旧内容，调用方应保证旧缓冲已不被异步任务使用。
        void reserve(size_t bytes)
        {
            if (bytes <= capacity)
                return;
            void *next{};
            check(cuCtxGetCurrent(&owner));
            check(cuMemAllocHost(&next, bytes));
            if (ptr)
                cuMemFreeHost(ptr);
            ptr = next;
            capacity = bytes;
        }

        ~HostBuffer()
        {
            if (ptr)
            {
                cuCtxPushCurrent(owner);
                cuMemFreeHost(ptr);
                CUcontext popped{};
                cuCtxPopCurrent(&popped);
            }
        }
    };

    using Clock = std::chrono::steady_clock;

    /// 使用单调时钟计算墙钟毫秒数，避免系统时间调整影响耗时。
    inline double elapsed(Clock::time_point start)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
} // namespace vision
