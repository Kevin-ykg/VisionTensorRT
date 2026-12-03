using System.Windows;

namespace VisionWpf;

/// <summary>应用生命周期入口；窗口主题在 Styles，离屏验证入口在 App.Validation。</summary>
public partial class App : Application
{
    /// <summary>启动验证模式或显示主窗口；模型在用户选择加载后初始化，不在此创建 CUDA 资源。</summary>
    protected override async void OnStartup(StartupEventArgs e)
    {
        if (await TryRunValidationAsync(e.Args))
            return;
        base.OnStartup(e);
        new MainWindow().Show();
    }
}
