#include "vision_api.h"
#include "tasks.hpp"
#include <mutex>
using namespace vision;

namespace
{
    static_assert(sizeof(VtConfig) == 48 && sizeof(VtObject) == 56 && sizeof(VtResult) == 72,
                  "Unsupported ABI packing or architecture");
    static_assert(sizeof(VtImage) == 24 && sizeof(VtBatchResult) == 48 && sizeof(VtBatchInfo) == 24,
                  "Unsupported batch ABI packing");
    // 错误只属于当前调用线程；调用者收到非零状态后立即读取并复制 UTF-8 文本。
    thread_local std::string lastError;

    // C ABI 只负责边界检查、分派、并发保护和异常转换，不包含任务算法。
    struct TaskHandle
    {
        std::unique_ptr<YoloTask> task;
        std::mutex mutex;

        /// 构造具体任务并独占其资源；mutex 串行化同一 handle 的推理、绘图和导出。
        TaskHandle(const wchar_t *path, const wchar_t *runtime, const VtConfig &config)
            : task(CreateTask(path, runtime, config))
        {
        }
    };

    /// 所有返回状态码的 ABI 入口共用异常屏障：0 成功，-1 标准异常，-2 未知异常。
    template <class F> int guarded(F f) noexcept
    {
        try
        {
            lastError.clear();
            f();
            return 0;
        }
        catch (const std::exception &e)
        {
            lastError = e.what();
            return -1;
        }
        catch (...)
        {
            lastError = "Unknown native failure";
            return -2;
        }
    }
} // namespace

/// 先把输出 handle 置空，校验 ABI/任务配置后构造；失败时不会交付半初始化对象。
int VT_CALL vt_create(const wchar_t *path, const wchar_t *runtime, const VtConfig *cfg, void **handle)
{
    if (handle)
        *handle = nullptr;
    return guarded(
        [&]
        {
            require(path && runtime && cfg && handle, "Null create argument");
            require(cfg->size == sizeof(VtConfig) && cfg->abi_version == 1, "ABI mismatch");
            require(cfg->task >= 0 && cfg->task <= 4 && cfg->classes > 0 && cfg->classes <= 100000 &&
                        cfg->width > 0 && cfg->height > 0 && cfg->width <= 8192 && cfg->height <= 8192,
                    "Invalid task/input contract");
            require(cfg->task != 1 || cfg->width == cfg->height,
                    "Classification requires a square model input");
            require(cfg->max_detections > 0 && cfg->max_detections <= 1000,
                    "Invalid maximum detection count");
            require(cfg->layout >= 0 && cfg->layout <= (cfg->task == 1 ? 2 : 1), "Invalid output layout");
            require(cfg->task != 3 || (cfg->keypoints > 0 && cfg->keypoints <= 512 &&
                                       (cfg->keypoint_dims == 2 || cfg->keypoint_dims == 3)),
                    "Invalid keypoint contract");
            require(cfg->task != 2 || (cfg->mask_channels > 0 && cfg->mask_channels <= 1024),
                    "Invalid mask contract");
            *handle = new TaskHandle(path, runtime, *cfg);
        });
}

/// 单图入口，结果指针借用任务内部内存；同一 handle 的下一次推理前需完成复制。
int VT_CALL vt_infer(void *h, const uint8_t *bgr, int w, int height, int stride, const VtOptions *opt,
                     VtResult *result)
{
    if (result)
        *result = {};
    return guarded(
        [&]
        {
            require(h && opt && result, "Null inference argument");
            auto &handle = *static_cast<TaskHandle *>(h);
            std::lock_guard<std::mutex> lock(handle.mutex);
            *result = handle.task->Detect({bgr, w, height, stride}, *opt);
        });
}

// 直接 C ABI 调用者必须先结束所有使用此 handle 的线程；SDK 的 gate 负责这一同步。
void VT_CALL vt_destroy(void *h)
{
    try
    {
        delete static_cast<TaskHandle *>(h);
    }
    catch (...)
    {
    }
}

/// 返回当前线程最近错误的 UTF-8 指针；后续 guarded 调用会改变其内容。
const char *VT_CALL vt_last_error()
{
    return lastError.c_str();
}

/// 串行导出最近一次成功推理的输入/输出，供离线数值比较。
int VT_CALL vt_dump_tensors(void *h, const wchar_t *folder)
{
    return guarded(
        [&]
        {
            require(h && folder, "Null dump argument");
            auto &handle = *static_cast<TaskHandle *>(h);
            std::lock_guard<std::mutex> lock(handle.mutex);
            handle.task->DumpTensors(folder);
        });
}

/// 供 C# SDK 检查原生接口版本；不是 TensorRT 或模型版本号。
int VT_CALL vt_abi_version()
{
    return 1;
}

/// 查询反序列化 engine 的真实 min/opt/max；调用方须先填写结构体 size/version。
int VT_CALL vt_get_batch_info(void *h, VtBatchInfo *info)
{
    return guarded(
        [&]
        {
            require(h && info && info->size == sizeof(VtBatchInfo) && info->version == 1,
                    "Batch info ABI mismatch");
            auto &handle = *static_cast<TaskHandle *>(h);
            std::lock_guard<std::mutex> lock(handle.mutex);
            *info = handle.task->BatchInfo();
        });
}

/// 把逐图 BGR24 描述转换为借用视图，锁内交给具体任务执行一次整批推理。
int VT_CALL vt_infer_batch(void *h, const VtImage *images, int count, const VtOptions *options,
                           VtBatchResult *result)
{
    if (result)
        *result = {};
    return guarded(
        [&]
        {
            require(h && images && options && result && count > 0 && count <= 64, "Invalid batch arguments");
            std::vector<ImageView> views;
            views.reserve(count);
            for (int i = 0; i < count; ++i)
            {
                require(images[i].reserved == 0, "Reserved batch image field must be zero");
                views.push_back({images[i].pixels, images[i].width, images[i].height, images[i].stride});
            }
            auto &handle = *static_cast<TaskHandle *>(h);
            std::lock_guard<std::mutex> lock(handle.mutex);
            *result = handle.task->DetectBatch(views.data(), count, *options);
        });
}

/// 校验借用结果与像素，再交给具体任务绘图；支持已复制的旧结果，不触发推理。
int VT_CALL vt_generate_image(void *h, const uint8_t *pixels, int width, int height, int stride,
                              const VtResult *result, const wchar_t *labels, int labelChars,
                              const VtSkeletonEdge *edges, int edgeCount, const VtRenderOptions *options,
                              uint8_t *destination, int destinationStride)
{
    return guarded(
        [&]
        {
            require(h && result && options, "Null render argument");
            RenderRequest request{{pixels, width, height, stride},
                                  *result,
                                  labels,
                                  labelChars,
                                  edges,
                                  edgeCount,
                                  *options,
                                  destination,
                                  destinationStride};
            ValidateRenderRequest(request);
            auto &handle = *static_cast<TaskHandle *>(h);
            std::lock_guard<std::mutex> lock(handle.mutex);
            handle.task->GenerateImage(request);
        });
}
