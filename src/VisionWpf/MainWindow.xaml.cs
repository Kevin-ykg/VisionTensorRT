using System.ComponentModel;
using System.Windows;

namespace VisionWpf;

public partial class MainWindow : Window
{
    private bool closing;
    private bool shutdownStarted;

    /// <summary>正常启动入口；使用同一个构造链初始化 XAML 和运行时 ViewModel。</summary>
    public MainWindow() : this(false)
    {
    }

    /// <summary>设计预览只用示例数据，不加载 GPU；运行窗口注册异步关闭清理。</summary>
    internal MainWindow(bool preview)
    {
        InitializeComponent();
        if (preview || DesignerProperties.GetIsInDesignMode(this))
        {
            DataContext = new DesignMainViewModel();
            return;
        }

        DataContext = new MainViewModel();
        Closing += OnClosing;
    }

    /// <summary>先阻止本次同步关闭，等待后台工作和资源释放完成后再关闭；重复关闭只执行一次清理。</summary>
    private async void OnClosing(object? sender, CancelEventArgs e)
    {
        if (closing)
            return;
        e.Cancel = true;
        // 用户重复点击关闭时只启动一次清理，等待后台一帧结束后才销毁窗口。
        if (shutdownStarted)
            return;
        shutdownStarted = true;
        await ((MainViewModel)DataContext).ShutdownAsync();
        closing = true;
        Close();
    }

    /// <summary>视图自身处理适应窗口操作，算法 ViewModel 不接管鼠标坐标或缩放状态。</summary>
    private void OnFitImageClick(object sender, RoutedEventArgs e) => ImageViewer.ResetView();
}
