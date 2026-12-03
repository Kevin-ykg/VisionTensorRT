#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef VisionNative_EXPORTS
#define VT_API __declspec(dllexport)
#else
#define VT_API __declspec(dllimport)
#endif
#define VT_CALL __cdecl
#ifdef __cplusplus
extern "C"
{
#endif
    // ABI 1，仅 x64、默认结构对齐。禁止在接口中使用 STL、C++ bool 或跨模块释放容器。
    // 除配置尺寸之外，返回坐标均为原图像素；错误返回非零，立即读取 vt_last_error。
    typedef struct
    {
        int32_t size, abi_version;
        int32_t task; // detect=0, classify=1, segment=2, pose=3, obb=4
        int32_t width, height, classes;
        int32_t layout; // BCN=0, BNC=1, BC=2
        int32_t keypoints, keypoint_dims, mask_channels, max_detections, device;
    } VtConfig;

    typedef struct
    {
        float confidence, iou;
        int32_t class_agnostic, max_detections;
    } VtOptions;

    typedef struct
    {
        float x, y, confidence;
    } VtKeypoint;

    typedef struct
    {
        float cx, cy, width, height, confidence, angle; // angle 为 OBB 弧度，其余框 angle=0。
        int32_t class_id, point_offset, point_count;
        int32_t mask_offset, mask_x, mask_y, mask_width, mask_height; // offset=-1 表示无掩膜。
    } VtObject;

    typedef struct
    {
        // 借用任务容器；不能 free，不能在下一次 infer/destroy 后继续读取。
        const VtObject *objects;
        const VtKeypoint *points;
        const uint8_t *masks;
        int32_t count, point_count, mask_bytes, reserved;
        double preprocess_ms, inference_ms, postprocess_ms, total_ms; // 单位 ms，不含解码/绘图。
    } VtResult;

    // 批量扩展保持旧 ABI 1 结构/函数不变。size/version 用于独立检查扩展版本。
    typedef struct
    {
        int32_t size, version, min_batch, opt_batch, max_batch, dynamic_batch;
    } VtBatchInfo;

    typedef struct
    {
        const uint8_t *pixels;
        int32_t width, height, stride, reserved;
    } VtImage;

    typedef struct
    {
        const VtResult *items;        // 按输入顺序，一张图一个结果；不做跨图 NMS。
        int32_t count, enqueue_count; // 成功的一批只提交一次 TensorRT enqueueV3。
        double preprocess_ms, inference_ms, postprocess_ms, total_ms; // 整批耗时，不能当作单图延迟。
    } VtBatchResult;

    VT_API int VT_CALL vt_get_batch_info(void *handle, VtBatchInfo *info);
    VT_API int VT_CALL vt_infer_batch(void *handle, const VtImage *images, int count,
                                      const VtOptions *options, VtBatchResult *result);
    // 路径为 UTF-16；runtime_path 是 nvinfer_11.dll 的绝对路径。成功后必须 vt_destroy。
    VT_API int VT_CALL vt_create(const wchar_t *engine_path, const wchar_t *runtime_path,
                                 const VtConfig *config, void **handle);
    // 输入 BGR24，正 stride >= width*3，内存在返回前有效且不修改。
    // handle 内部锁仅覆盖本次调用；读取 result 期间也不能让另一线程再次 infer/destroy。
    VT_API int VT_CALL vt_infer(void *handle, const uint8_t *bgr, int width, int height, int stride,
                                const VtOptions *options, VtResult *result);
    VT_API void VT_CALL vt_destroy(void *handle);
    VT_API const char *VT_CALL vt_last_error(void); // 线程局部 UTF-8，C++ 异常不会跨 ABI。
    VT_API int VT_CALL vt_dump_tensors(void *handle, const wchar_t *folder);
    VT_API int VT_CALL vt_abi_version(void);

    // 渲染扩展保持 ABI 1 现有结构不变。输出 BGR24 由调用者分配并拥有。
    typedef struct
    {
        int32_t size, version;
        float line_width, font_size, mask_opacity, keypoint_threshold;
        int32_t show_labels, show_confidence;
    } VtRenderOptions;

    typedef struct
    {
        int32_t from, to;
    } VtSkeletonEdge;

    // labels: 按 class_id 排列的 UTF-16 NUL 分隔字符串块，label_chars 含末尾 NUL。
    // destination_stride 必须 >= width*3 且为 4 的倍数，容量 >= stride*height。
    // version 1 复制源图再绘制全部标注，输入输出不得重叠。
    // version 2/3 要求输入输出同一缓冲区且 stride 相同，分别原位绘制分割掩膜与矢量标注。
    // 所有指针在同步调用返回前保持有效。
    VT_API int VT_CALL vt_generate_image(void *handle, const uint8_t *bgr, int width, int height, int stride,
                                         const VtResult *result, const wchar_t *labels, int label_chars,
                                         const VtSkeletonEdge *edges, int edge_count,
                                         const VtRenderOptions *options, uint8_t *destination,
                                         int destination_stride);
#ifdef __cplusplus
}
#endif
