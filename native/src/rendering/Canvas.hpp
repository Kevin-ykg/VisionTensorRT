#pragma once
#include "../core/TaskData.hpp"
#include <objidl.h>
#include <gdiplus.h>

namespace vision
{
    // 每个任务持有独立 token，在显式创建/释放模型时初始化/关闭；禁止放入 DllMain。
    class RenderRuntime
    {
        ULONG_PTR token_{};

    public:
        RenderRuntime();
        ~RenderRuntime();
        RenderRuntime(const RenderRuntime &) = delete;
        RenderRuntime &operator=(const RenderRuntime &) = delete;
    };

    // 全部字段借用调用方内存，仅本次同步绘图有效；destination 必须与输入不重叠。
    struct RenderRequest
    {
        ImageView image;
        const VtResult &result;
        const wchar_t *labels;
        int labelChars;
        const VtSkeletonEdge *edges;
        int edgeCount;
        const VtRenderOptions &options;
        uint8_t *destination;
        int destinationStride;
    };

    void ValidateRenderRequest(const RenderRequest &request);

    // 只提供绘图原语；任务决定画什么、遍历顺序以及 OBB 角点/骨架连线。
    class Canvas
    {
        const RenderRequest &request_;
        std::vector<std::wstring> labels_;
        // Graphics 引用 Bitmap，按成员逆序先释放 Graphics，最后释放 Bitmap。
        std::unique_ptr<Gdiplus::Bitmap> bitmap_;
        std::unique_ptr<Gdiplus::Graphics> graphics_;
        Gdiplus::Graphics &Graphics();
        std::wstring Label(const VtObject &object) const;
        void Text(const std::wstring &text, float x, float y, int classId);

    public:
        explicit Canvas(const RenderRequest &request);
        void Rectangle(const VtObject &object);
        void Polygon(const std::array<std::array<float, 2>, 4> &points, int classId);
        void ObjectLabel(const VtObject &object);
        void ClassificationLabel(const VtObject &object, int rank);
        void Mask(const VtObject &object);
        void Keypoint(const VtKeypoint &point, int classId);
        void Bone(const VtKeypoint &from, const VtKeypoint &to, int classId);
    };
} // namespace vision
