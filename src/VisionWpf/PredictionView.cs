using System.Windows;
using System.Windows.Input;
using System.Windows.Media;

namespace VisionWpf;

/// <summary>标注图查看器：滚轮围绕光标缩放、左键拖动；变换仅作用于显示。</summary>
public sealed class PredictionView : FrameworkElement
{
    private readonly ImageViewport viewport = new();
    // WPF 输入事件使用 DIP（1/96 英寸），不直接修改原图像素坐标或 SDK 结果。
    private Point lastMouse;
    public static readonly DependencyProperty FrameProperty = DependencyProperty.Register(
        nameof(Frame),
        typeof(DisplayFrame),
        typeof(PredictionView),
        new FrameworkPropertyMetadata(null, FrameworkPropertyMetadataOptions.AffectsRender, OnFrameChanged));

    public DisplayFrame? Frame
    {
        get => (DisplayFrame?)GetValue(FrameProperty);
        set => SetValue(FrameProperty, value);
    }

    /// <summary>开启边界裁剪和键盘焦点支持；鼠标操作只影响此显示控件。</summary>
    public PredictionView()
    {
        ClipToBounds = true;
        Focusable = true;
    }

    /// <summary>依赖属性变化时同步原图尺寸；清空显示必须释放鼠标捕获，连续视频帧保持当前缩放。</summary>
    private static void OnFrameChanged(DependencyObject sender, DependencyPropertyChangedEventArgs e)
    {
        var view = (PredictionView)sender;
        var image = ((DisplayFrame?)e.NewValue)?.Image;
        // 视频同尺寸帧不重置视口；换输入时 ViewModel 先清空 Frame，再显示新结果。
        view.viewport.SetImage(image?.PixelWidth ?? 0, image?.PixelHeight ?? 0);
        if (image is null && view.IsMouseCaptured)
            view.ReleaseMouseCapture();
        view.Cursor = image is null ? Cursors.Arrow : view.IsMouseCaptured ? Cursors.SizeAll : Cursors.Hand;
    }

    /// <summary>复位显示变换并请求重绘，绑定的 DisplayFrame 和导出缓存保持原值。</summary>
    public void ResetView()
    {
        viewport.Reset();
        InvalidateVisual();
    }

    internal double Zoom => viewport.Zoom;

    /// <summary>封装缩放计算与重绘通知，供实际滚轮事件和离屏回归共用。</summary>
    internal void ZoomAt(Point point, int wheelDelta)
    {
        viewport.ZoomAt(point.X, point.Y, wheelDelta);
        InvalidateVisual();
    }

    /// <summary>封装平移计算与重绘通知，delta 是视口坐标差值。</summary>
    internal void PanBy(Vector delta)
    {
        viewport.DragBy(delta.X, delta.Y);
        InvalidateVisual();
    }

    /// <summary>布局改变后重新计算适应比例，保证窗口缩放或最大化时图像不拉伸。</summary>
    protected override void OnRenderSizeChanged(SizeChangedInfo info)
    {
        base.OnRenderSizeChanged(info);
        viewport.Resize(ActualWidth, ActualHeight);
        InvalidateVisual();
    }

    /// <summary>在控件区域绘制透明命中背景及变换后的标注图；框/掩膜已由 C++ 烘焙到像素中。</summary>
    protected override void OnRender(DrawingContext drawing)
    {
        base.OnRender(drawing);
        // 透明背景使黑边区域也能收到滚轮/拖动事件。
        drawing.DrawRectangle(Brushes.Transparent, null, new Rect(RenderSize));
        if (Frame is not { } frame || viewport.Scale <= 0)
            return;
        drawing.DrawImage(frame.Image, new Rect(viewport.Left, viewport.Top, viewport.Width, viewport.Height));
    }

    /// <summary>以当前光标位置为缩放锚点并消费滚轮事件，避免滚轮同时滚动其他容器。</summary>
    protected override void OnMouseWheel(MouseWheelEventArgs e)
    {
        base.OnMouseWheel(e);
        if (Frame is null)
            return;
        var point = e.GetPosition(this);
        ZoomAt(point, e.Delta);
        e.Handled = true;
    }

    /// <summary>记录拖动起点并捕获鼠标，使指针移出图像区域时仍能连续拖动。</summary>
    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        base.OnMouseLeftButtonDown(e);
        if (Frame is null)
            return;
        Focus();
        lastMouse = e.GetPosition(this);
        if (CaptureMouse())
            Cursor = Cursors.SizeAll;
        e.Handled = true;
    }

    /// <summary>只有捕获且左键按下时平移；检测到按钮已松开时主动结束捕获。</summary>
    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        if (!IsMouseCaptured)
            return;
        if (e.LeftButton != MouseButtonState.Pressed)
        {
            ReleaseMouseCapture();
            return;
        }

        var point = e.GetPosition(this);
        PanBy(point - lastMouse);
        lastMouse = point;
        e.Handled = true;
    }

    /// <summary>结束本控件的拖动操作；释放事件不改变当前缩放和平移结果。</summary>
    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e)
    {
        base.OnMouseLeftButtonUp(e);
        if (!IsMouseCaptured)
            return;
        ReleaseMouseCapture();
        e.Handled = true;
    }

    /// <summary>处理窗口失焦等外部中断，恢复普通查看光标，避免停留在拖动状态。</summary>
    protected override void OnLostMouseCapture(MouseEventArgs e)
    {
        base.OnLostMouseCapture(e);
        Cursor = Frame is null ? Cursors.Arrow : Cursors.Hand;
    }
}
