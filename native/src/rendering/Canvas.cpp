#include "Canvas.hpp"
#include <sstream>
#include <iomanip>

namespace vision
{
    namespace
    {
        /// 将 GDI+ 状态转为异常，再由统一 C ABI 边界转换成错误码。
        void drawCheck(Gdiplus::Status status)
        {
            require(status == Gdiplus::Ok, "GDI+ drawing failed: " + std::to_string(status));
        }

        /// 按类别索引循环选择固定调色板，使不同帧的同类目标保持同色。
        Gdiplus::Color ColorFor(int id)
        {
            static const std::array<Gdiplus::Color, 4> colors = {
                Gdiplus::Color(255, 60, 220, 177), Gdiplus::Color(255, 255, 189, 91),
                Gdiplus::Color(255, 91, 173, 255), Gdiplus::Color(255, 222, 127, 239)};
            return colors[static_cast<size_t>(id) % colors.size()];
        }
    } // namespace

    /// 显式初始化本任务的 GDI+ token；避免在 DLL 加载锁内启动图形系统。
    RenderRuntime::RenderRuntime()
    {
        Gdiplus::GdiplusStartupInput options;
        drawCheck(Gdiplus::GdiplusStartup(&token_, &options, nullptr));
    }

    /// 释放本任务的 GDI+ token；绘图对象必须在此之前析构。
    RenderRuntime::~RenderRuntime()
    {
        if (token_)
            Gdiplus::GdiplusShutdown(token_);
    }

    /// 先复制原图到调用方输出并解析 UTF-16 标签；Canvas 不接管像素和结果的所有权。
    Canvas::Canvas(const RenderRequest &request) : request_(request)
    {
        // 输入可有行填充；输出行按 GDI+ 要求对齐到 4 字节，不修改源图。
        if (request.options.version == 1)
            for (int y = 0; y < request.image.height; ++y)
            {
                auto *row = request.destination + size_t(y) * request.destinationStride;
                std::memcpy(row, request.image.pixels + size_t(y) * request.image.stride,
                            size_t(request.image.width) * 3);
                std::memset(row + request.image.width * 3, 0,
                            request.destinationStride - request.image.width * 3);
            }
        int start = 0;
        for (int i = 0; i < request.labelChars; ++i)
            if (request.labels[i] == 0)
            {
                labels_.emplace_back(request.labels + start, request.labels + i);
                start = i + 1;
            }
    }

    /// 首次需要矢量/文字时才创建 Graphics，保证 CPU 掩膜混色发生在 GDI+ 绘图之前。
    Gdiplus::Graphics &Canvas::Graphics()
    {
        // 延迟创建，保证分割掩膜的 CPU 混合先完成，不与 GDI+ 的缓存读写交错。
        if (!graphics_)
        {
            bitmap_ = std::make_unique<Gdiplus::Bitmap>(request_.image.width, request_.image.height,
                                                        request_.destinationStride, PixelFormat24bppRGB,
                                                        request_.destination);
            drawCheck(bitmap_->GetLastStatus());
            graphics_ = std::make_unique<Gdiplus::Graphics>(bitmap_.get());
            drawCheck(graphics_->GetLastStatus());
            drawCheck(graphics_->SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias));
            drawCheck(graphics_->SetTextRenderingHint(Gdiplus::TextRenderingHintAntiAliasGridFit));
        }
        return *graphics_;
    }

    /// 把结果的中心宽高转换为左上角宽高，在原图像素空间绘制轴对齐框。
    void Canvas::Rectangle(const VtObject &object)
    {
        Gdiplus::Pen pen(ColorFor(object.class_id), request_.options.line_width);
        drawCheck(Graphics().DrawRectangle(&pen, object.cx - object.width / 2, object.cy - object.height / 2,
                                           object.width, object.height));
    }

    /// 连接四个已还原到原图的角点，供 OBB 任务绘制旋转框。
    void Canvas::Polygon(const std::array<std::array<float, 2>, 4> &points, int classId)
    {
        std::array<Gdiplus::PointF, 4> vertices;
        for (size_t i = 0; i < 4; ++i)
            vertices[i] = {points[i][0], points[i][1]};
        Gdiplus::Pen pen(ColorFor(classId), request_.options.line_width);
        drawCheck(Graphics().DrawPolygon(&pen, vertices.data(), 4));
    }

    /// 按选项组合类别名与置信度；无标签时以类别编号代替。
    std::wstring Canvas::Label(const VtObject &object) const
    {
        std::wostringstream text;
        if (request_.options.show_labels)
            text << (size_t(object.class_id) < labels_.size() ? labels_[object.class_id]
                                                              : std::to_wstring(object.class_id));
        if (request_.options.show_confidence)
        {
            if (request_.options.show_labels)
                text << L"  ";
            text << std::fixed << std::setprecision(1) << object.confidence * 100 << L"%";
        }
        return text.str();
    }

    /// 测量并限制文字位置，先绘制类别色背景，再绘制可读的标签文字。
    void Canvas::Text(const std::wstring &text, float x, float y, int classId)
    {
        if (text.empty())
            return;
        auto &graphics = Graphics();
        Gdiplus::Font font(L"Microsoft YaHei UI", request_.options.font_size, Gdiplus::FontStyleRegular,
                           Gdiplus::UnitPixel);
        drawCheck(font.GetLastStatus());
        Gdiplus::RectF bounds;
        drawCheck(graphics.MeasureString(text.c_str(), static_cast<INT>(text.size()), &font,
                                         Gdiplus::PointF(0, 0), &bounds));
        x = std::clamp(x, 0.f, std::max(0.f, request_.image.width - bounds.Width - 6));
        y = std::clamp(y, 0.f, std::max(0.f, request_.image.height - bounds.Height - 4));
        Gdiplus::SolidBrush background(ColorFor(classId)), foreground(Gdiplus::Color(255, 0, 0, 0));
        drawCheck(graphics.FillRectangle(&background, x, y, bounds.Width + 6, bounds.Height + 4));
        drawCheck(graphics.DrawString(text.c_str(), static_cast<INT>(text.size()), &font,
                                      Gdiplus::PointF(x + 3, y + 2), &foreground));
    }

    /// 把检测标签放在框的左上方；具体越界调整由 Text 统一处理。
    void Canvas::ObjectLabel(const VtObject &object)
    {
        Text(Label(object), object.cx - object.width / 2,
             object.cy - object.height / 2 - request_.options.font_size * 1.6f, object.class_id);
    }

    /// 按排名纵向排列分类结果，不使用检测框坐标。
    void Canvas::ClassificationLabel(const VtObject &object, int rank)
    {
        const auto label = Label(object);
        if (!label.empty())
            Text(std::to_wstring(rank + 1) + L". " + label, 8, 8 + rank * request_.options.font_size * 1.8f,
                 object.class_id);
    }

    /// 按 ROI 内二值掩膜与 opacity 混色；只影响非零掩膜像素，保持输出 stride。
    void Canvas::Mask(const VtObject &object)
    {
        if (object.mask_offset < 0)
            return;
        require(!graphics_, "Draw masks before overlays");
        const auto color = ColorFor(object.class_id);
        const auto alpha = request_.options.mask_opacity;
        for (int y = 0; y < object.mask_height; ++y)
            for (int x = 0; x < object.mask_width; ++x)
            {
                if (!request_.result.masks[object.mask_offset + size_t(y) * object.mask_width + x])
                    continue;
                auto *pixel = request_.destination + size_t(y + object.mask_y) * request_.destinationStride +
                              (x + object.mask_x) * 3;
                const std::array<BYTE, 3> channels = {color.GetB(), color.GetG(), color.GetR()};
                for (int c = 0; c < 3; ++c)
                    pixel[c] =
                        static_cast<uint8_t>(std::lround(pixel[c] * (1 - alpha) + channels[c] * alpha));
            }
    }

    /// 仅绘制置信度达到阈值的点；关键点坐标已由任务还原到原图。
    void Canvas::Keypoint(const VtKeypoint &point, int classId)
    {
        if (point.confidence <= request_.options.keypoint_threshold)
            return;
        const float radius = std::max(2.f, request_.options.line_width * 1.5f);
        Gdiplus::SolidBrush brush(ColorFor(classId));
        drawCheck(Graphics().FillEllipse(&brush, point.x - radius, point.y - radius, radius * 2, radius * 2));
    }

    /// 两个端点均达到阈值才绘制骨架边；连接关系由部署契约提供。
    void Canvas::Bone(const VtKeypoint &from, const VtKeypoint &to, int classId)
    {
        if (from.confidence <= request_.options.keypoint_threshold ||
            to.confidence <= request_.options.keypoint_threshold)
            return;
        Gdiplus::Pen pen(ColorFor(classId), request_.options.line_width);
        drawCheck(Graphics().DrawLine(&pen, from.x, from.y, to.x, to.y));
    }
} // namespace vision
