using System.IO;
using System.Windows;

namespace VisionWpf;

public partial class App
{
    /// <summary>复用真实窗口执行保存及视口不影响导出回归；输出旁路报告供验证脚本读取。</summary>
    private async Task RunSaveChecksAsync(string[] args)
    {
        ShutdownMode = ShutdownMode.OnExplicitShutdown;
        MainViewModel? vm = null;
        int code = 0;
        try
        {
            var window = new MainWindow();
            MainWindow = window;
            vm = (MainViewModel)window.DataContext;
            bool video = args[0] != "--save-smoke";
            if (video)
                await vm.LoadVideoSampleAsync(
                    args[1],
                    args[2],
                    args[0] == "--stop-save-smoke" ? int.MaxValue : int.Parse(args[5]),
                    int.Parse(args[4]),
                    args[0] == "--stop-save-smoke" ? int.Parse(args[5]) : null);
            else
                await vm.LoadSampleAsync(args[1], args[2]);
            // 开关只控制下一份输入，不能因为用户关闭开关就丢弃已完成的可保存结果。
            vm.EnableResultSaving = false;
            if (!vm.CanSave || !vm.HasResultCache)
                throw new InvalidOperationException("关闭保存开关不应删除上一份已完成结果。");
            vm.EnableResultSaving = true;
            if (!vm.CanSave || !vm.SaveCommand.CanExecute(null))
                throw new InvalidOperationException("结果完成后保存按钮不可用。");
            System.Windows.Input.CommandManager.InvalidateRequerySuggested();
            await Dispatcher.InvokeAsync(() =>
            {
            }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
            SavePreview(window, args[3]);
            string destination = args[3] + (video ? ".result.mp4" : ".result.png");
            await vm.ExportResultAsync(destination, overwrite: true);
            // 先走实际滚轮路由，再调用拖动共用的位移函数；验证视口变换不进入导出路径。
            var view = window.ImageViewer;
            var wheel = new System.Windows.Input.MouseWheelEventArgs(System.Windows.Input.Mouse.PrimaryDevice, Environment.TickCount, 240)
            {
                RoutedEvent = UIElement.MouseWheelEvent
            };
            view.RaiseEvent(wheel);
            if (!wheel.Handled || view.Zoom <= 1)
                throw new InvalidOperationException("预览未处理滚轮缩放。");
            view.PanBy(new Vector(95, -45));
            SavePreview(window, args[3] + ".zoom.png");
            await vm.ExportResultAsync(destination + ".copy" + Path.GetExtension(destination), overwrite: true);
            if (!File.ReadAllBytes(destination)
                .SequenceEqual(File.ReadAllBytes(destination + ".copy" + Path.GetExtension(destination))))
                throw new InvalidOperationException("视口缩放影响了保存内容。");
            view.ResetView();
            SavePreview(window, args[3] + ".reset.png");
            if (!File.ReadAllBytes(args[3]).SequenceEqual(File.ReadAllBytes(args[3] + ".reset.png")))
                throw new InvalidOperationException("适应窗口未恢复原始预览。");
            if (File.ReadAllBytes(args[3]).SequenceEqual(File.ReadAllBytes(args[3] + ".zoom.png")))
                throw new InvalidOperationException("缩放没有改变预览画面。");
            File.WriteAllText(
                args[3] + ".checks.json",
                System.Text.Json.JsonSerializer.Serialize(
                new
                {
                    passed = true,
                    vm.CanSave,
                    vm.SaveDescription,
                    vm.VideoFrames,
                    vm.VideoBatches,
                    vm.LastBatchSize,
                    vm.VideoAverageFps,
                    destination
                }));
        }
        catch (Exception ex)
        {
            code = 1;
            File.WriteAllText(args[3] + ".error.txt", ex.ToString());
        }
        finally
        {
            if (vm is not null)
                await vm.ShutdownAsync();
        }

        Shutdown(code);
    }
}
