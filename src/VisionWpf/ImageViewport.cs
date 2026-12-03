namespace VisionWpf;

/// <summary>
/// 只计算原图到预览区域的变换，不修改图片或检测坐标。
/// Zoom=1 表示等比例适应窗口；平移单位是 WPF 的设备无关像素（DIP）。
/// 独立于鼠标和 WPF，便于验证缩放锚点与窗口大小变化。
/// </summary>
internal sealed class ImageViewport
{
    private double imageWidth, imageHeight, viewWidth, viewHeight;

    public double Zoom { get; private set; } = 1;

    public double PanX { get; private set; }

    public double PanY { get; private set; }

    public double Scale => imageWidth > 0 &&
        imageHeight > 0
        ? Math.Min(viewWidth / imageWidth, viewHeight / imageHeight) * Zoom
        : 0;

    public double Left => (viewWidth - imageWidth * Scale) / 2 + PanX;

    public double Top => (viewHeight - imageHeight * Scale) / 2 + PanY;

    public double Width => imageWidth * Scale;

    public double Height => imageHeight * Scale;

    /// <summary>记录原图像素尺寸；同尺寸视频帧保留观察位置，尺寸变化或清空输入时重置。</summary>
    public void SetImage(double width, double height)
    {
        if (width == imageWidth && height == imageHeight)
            return;
        imageWidth = width;
        imageHeight = height;
        Reset();
    }

    /// <summary>更新可视区域的 DIP 尺寸，同时调整平移量，使原图上被观察的中心位置保持一致。</summary>
    public void Resize(double width, double height)
    {
        double oldScale = Scale;
        viewWidth = Math.Max(0, width);
        viewHeight = Math.Max(0, height);
        // 保持窗口中心所对应的原图位置，避免窗口调整大小后观察位置跳变。
        if (oldScale > 0)
        {
            PanX *= Scale / oldScale;
            PanY *= Scale / oldScale;
        }
    }

    /// <summary>x/y 为鼠标在视口中的 DIP 坐标，wheelDelta 为滚轮增量；围绕光标缩放并限制相对适应比例。</summary>
    public void ZoomAt(double x, double y, int wheelDelta)
    {
        if (Scale <= 0)
            return;
        double previous = Zoom;
        Zoom = Math.Clamp(Zoom * Math.Pow(1.2, wheelDelta / 120.0), 0.1, 32);
        double ratio = Zoom / previous;
        // 光标下面的原图像素保持不动，而非固定以图片中心缩放。
        PanX = x - viewWidth / 2 - (x - viewWidth / 2 - PanX) * ratio;
        PanY = y - viewHeight / 2 - (y - viewHeight / 2 - PanY) * ratio;
    }

    /// <summary>累加两次鼠标位置之间的 DIP 差值，不修改 SDK 的原图坐标或像素。</summary>
    public void DragBy(double x, double y)
    {
        PanX += x;
        PanY += y;
    }

    /// <summary>恢复适应窗口比例并清零平移，由换输入或适应窗口按钮触发。</summary>
    public void Reset()
    {
        Zoom = 1;
        PanX = 0;
        PanY = 0;
    }
}
