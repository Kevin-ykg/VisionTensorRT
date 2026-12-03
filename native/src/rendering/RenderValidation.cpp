#include "Canvas.hpp"

namespace vision
{
    /// 在访问裸指针前检查图像、结果偏移、标签长度和输出区；拒绝输入输出内存重叠。
    void ValidateRenderRequest(const RenderRequest &r)
    {
        ValidateImage(r.image);
        require(r.destination && r.destinationStride >= r.image.width * 3 && r.destinationStride % 4 == 0,
                "Invalid render destination stride");
        require(size_t(r.destinationStride) * r.image.height <= 512ULL * 1024 * 1024,
                "Render image exceeds memory limit");
        const auto source = reinterpret_cast<uintptr_t>(r.image.pixels),
                   destination = reinterpret_cast<uintptr_t>(r.destination);
        const size_t sourceBytes = size_t(r.image.height - 1) * r.image.stride + r.image.width * 3,
                     destinationBytes = size_t(r.destinationStride) * r.image.height;
        require(source <= UINTPTR_MAX - sourceBytes && destination <= UINTPTR_MAX - destinationBytes,
                "Image pointer overflow");
        const auto &o = r.options;
        require(o.size == sizeof(VtRenderOptions) && o.version >= 1 && o.version <= 3, "Render ABI mismatch");
        if (o.version == 1)
            require(source + sourceBytes <= destination || destination + destinationBytes <= source,
                    "Render source/destination overlap");
        else
            require(source == destination && r.image.stride == r.destinationStride,
                    "Overlay requires the same source and destination buffer");
        require(std::isfinite(o.line_width) && o.line_width > 0 && o.line_width <= 100 &&
                    std::isfinite(o.font_size) && o.font_size >= 1 && o.font_size <= 512,
                "Invalid render line/font size");
        require(std::isfinite(o.mask_opacity) && o.mask_opacity >= 0 && o.mask_opacity <= 1 &&
                    std::isfinite(o.keypoint_threshold) && o.keypoint_threshold >= 0 &&
                    o.keypoint_threshold <= 1,
                "Invalid render opacity/threshold");
        // 校验顺序必须先数量/非空再访问元素，最后检查 ROI/偏移；错误优先级与 C ABI 保持一致。
        const auto &result = r.result;
        require(result.count >= 0 && result.count <= 1000 && result.point_count >= 0 &&
                    result.point_count <= 512000 && result.mask_bytes >= 0 &&
                    result.mask_bytes <= 256 * 1024 * 1024,
                "Invalid render result sizes");
        require((!result.count || result.objects) && (!result.point_count || result.points) &&
                    (!result.mask_bytes || result.masks),
                "Missing render result buffer");
        require(r.labelChars >= 0 && r.labelChars <= 16 * 1024 * 1024 && (!r.labelChars || r.labels),
                "Invalid label block");
        require(!r.labelChars || r.labels[r.labelChars - 1] == 0, "Label block must terminate with NUL");
        require(r.edgeCount >= 0 && r.edgeCount <= 4096 && (!r.edgeCount || r.edges), "Invalid skeleton");
        for (int i = 0; i < r.edgeCount; ++i)
            require(r.edges[i].from >= 0 && r.edges[i].to >= 0, "Negative skeleton index");
        for (int i = 0; i < result.point_count; ++i)
        {
            const auto p = result.points[i];
            require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.confidence),
                    "Non-finite keypoint");
        }
        for (int i = 0; i < result.count; ++i)
        {
            const auto &object = result.objects[i];
            require(object.class_id >= 0 && std::isfinite(object.cx) && std::isfinite(object.cy) &&
                        std::isfinite(object.width) && std::isfinite(object.height) &&
                        std::isfinite(object.angle) && std::isfinite(object.confidence) &&
                        object.width >= 0 && object.height >= 0,
                    "Invalid render object");
            require(object.point_offset >= 0 && object.point_count >= 0 &&
                        int64_t(object.point_offset) + object.point_count <= result.point_count,
                    "Keypoint range exceeds buffer");
            if (object.mask_offset >= 0)
            {
                require(object.mask_width >= 0 && object.mask_height >= 0 && object.mask_x >= 0 &&
                            object.mask_y >= 0 &&
                            int64_t(object.mask_x) + object.mask_width <= r.image.width &&
                            int64_t(object.mask_y) + object.mask_height <= r.image.height,
                        "Mask ROI exceeds image");
                require(int64_t(object.mask_offset) + int64_t(object.mask_width) * object.mask_height <=
                            result.mask_bytes,
                        "Mask range exceeds buffer");
            }
        }
    }
} // namespace vision
