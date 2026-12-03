using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace VisionWpf;

public partial class App
{
    /// <summary>复用真实窗口执行设计预览回归；输出旁路报告供验证脚本读取。</summary>
    private void RunDesignChecks(string[] args)
    {
        ShutdownMode = ShutdownMode.OnExplicitShutdown;
        try
        {
            var window = new MainWindow(preview: true);
            MainWindow = window;
            SavePreview(window, args[1]);
            Shutdown(0);
        }
        catch (Exception ex)
        {
            File.WriteAllText(args[1] + ".error.txt", ex.ToString());
            Shutdown(1);
        }
    }

    /// <summary>复用真实窗口执行模型目录发现回归；输出旁路报告供验证脚本读取。</summary>
    private async Task RunCatalogChecksAsync(string[] args)
    {
        ShutdownMode = ShutdownMode.OnExplicitShutdown;
        try
        {
            var window = new MainWindow();
            MainWindow = window;
            var vm = (MainViewModel)window.DataContext;
            string manifest = vm.SelectedModel?.Path ?? throw new InvalidOperationException("未发现可部署模型。");
            await vm.LoadSampleAsync(manifest, args[1]);
            vm.RefreshModelsCommand.Execute(null);
            if (vm.SelectedModel?.Path != manifest)
                throw new InvalidOperationException("刷新模型列表后未保留当前选择。");
            System.Windows.Input.CommandManager.InvalidateRequerySuggested();
            await Dispatcher.InvokeAsync(() =>
            {
            }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
            SavePreview(window, args[2]);
            File.WriteAllText(
                args[2] + ".models.json",
                System.Text.Json.JsonSerializer.Serialize(
                new
                {
                    vm.Models,
                    vm.SelectedModel,
                    vm.BatchSizes,
                    vm.SelectedBatchSize,
                    vm.ModelCatalogText
                }));
            await vm.ShutdownAsync();
            Shutdown(0);
        }
        catch (Exception ex)
        {
            File.WriteAllText(args[2] + ".error.txt", ex.ToString());
            Shutdown(1);
        }
    }

    /// <summary>复用真实窗口执行推理、视频及仅预览模式回归；输出旁路报告供验证脚本读取。</summary>
    private async Task RunPreviewChecksAsync(string[] args)
    {
        ShutdownMode = ShutdownMode.OnExplicitShutdown;
        try
        {
            var window = new MainWindow();
            MainWindow = window;
            var vm = (MainViewModel)window.DataContext;
            bool previewOnly = args[0] is "--preview-smoke" or "--video-preview-smoke" or "--stop-preview-smoke";
            vm.EnableResultSaving = !previewOnly;
            // 实际处理中尝试切换，验证即使绕过控件也无法改动本次输入的保存策略。
            vm.PropertyChanged += (_, change) =>
            {
                if (change.PropertyName == nameof(vm.CanChange) && !vm.CanChange)
                {
                    vm.EnableResultSaving = previewOnly;
                    if (vm.EnableResultSaving != !previewOnly)
                        throw new InvalidOperationException("处理中不应允许改变保存开关。");
                }
            };
            if (args[0] is "--video-smoke" or "--video-preview-smoke" or "--stop-preview-smoke")
            {
                await vm.LoadVideoSampleAsync(
                    args[1],
                    args[2],
                    args[0] == "--stop-preview-smoke" ? int.MaxValue : args.Length == 6 ? int.Parse(args[5]) : 60,
                    args.Length == 6 ? int.Parse(args[4]) : null,
                    args[0] == "--stop-preview-smoke" ? int.Parse(args[5]) : null);
                File.WriteAllText(
                    args[3] + ".fps.json",
                    System.Text.Json.JsonSerializer.Serialize(
                    new
                    {
                        vm.VideoFrames,
                        vm.VideoAverageFps,
                        vm.VideoFpsText,
                        vm.VideoProgressText,
                        vm.VideoBatches,
                        vm.LastBatchSize,
                        vm.SelectedBatchSize,
                        vm.BatchTimingText
                    }));
            }
            else
                await vm.LoadSampleAsync(args[1], args[2]);
            if (previewOnly)
            {
                if (vm.CanSave || vm.HasResultCache || vm.CachedFrameCount != 0 || vm.Frame is null)
                    throw new InvalidOperationException("仅预览应有显示结果，但不创建保存会话。");
                vm.EnableResultSaving = true;
                if (vm.CanSave)
                    throw new InvalidOperationException("重新开启开关不能补造上一输入的缓存。");
                vm.EnableResultSaving = false;
            }
            File.WriteAllText(
                args[3] + ".saving.json",
                System.Text.Json.JsonSerializer.Serialize(new
                {
                    vm.EnableResultSaving,
                    vm.HasResultCache,
                    vm.CachedFrameCount,
                    vm.CanSave,
                    vm.SaveDescription,
                    hasPreview = vm.Frame is not null,
                    vm.VideoFrames
                }));
            System.Windows.Input.CommandManager.InvalidateRequerySuggested();
            await Dispatcher.InvokeAsync(() =>
            {
            }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
            SavePreview(window, args[3]);
            var native = System.Diagnostics.Process.GetCurrentProcess()
                .Modules.Cast<System.Diagnostics.ProcessModule>()
                .First(m => string.Equals(m.ModuleName, "VisionNative.dll", StringComparison.OrdinalIgnoreCase));
            File.WriteAllText(args[3] + ".native.txt", native.FileName);
            await vm.ShutdownAsync();
            Shutdown(0);
        }
        catch (Exception ex)
        {
            File.WriteAllText(args[3] + ".error.txt", ex.ToString());
            Shutdown(1);
        }
    }

    /// <summary>离屏测量和排列实际窗口内容，再编码 PNG；只用于界面回归，用户保存使用原尺寸 ResultSession。</summary>
    private static void SavePreview(MainWindow window, string path)
    {
        var content = (FrameworkElement)window.Content;
        content.DataContext = window.DataContext;
        content.Measure(new Size(1320, 850));
        content.Arrange(new Rect(0, 0, 1320, 850));
        content.UpdateLayout();
        var bitmap = new RenderTargetBitmap(1320, 850, 96, 96, PixelFormats.Pbgra32);
        bitmap.Render(content);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(bitmap));
        using var file = File.Create(path);
        encoder.Save(file);
    }
}
