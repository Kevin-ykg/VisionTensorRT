using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using System.Windows;

namespace VisionWpf;

public partial class App
{
    /// <summary>
    /// 同一实例、同一图片、真实 WPF 处理路径的间隔响应测试；不在每张图片前重载模型。
    /// 参数：manifest、image、输出 PNG、on/off。每轮等待 10 秒；预热等待包含在响应计时中。
    /// </summary>
    private async Task RunImageLatencyChecksAsync(string[] args)
    {
        ShutdownMode = ShutdownMode.OnExplicitShutdown;
        MainViewModel? vm = null;
        int code = 0;
        try
        {
            if (args[4] is not ("on" or "off"))
                throw new ArgumentException("低延迟模式必须为 on 或 off。");
            var window = new MainWindow();
            MainWindow = window;
            vm = (MainViewModel)window.DataContext;
            vm.EnableLowLatency = args[4] == "on";
            vm.EnableResultSaving = false;
            await vm.LoadSampleAsync(args[1], args[2]);
            var rows = new List<object>();

            string Fingerprint()
            {
                var frame = vm.Frame ?? throw new InvalidOperationException("图片未交付。");
                // 包括分割掩膜，排除计时；后台预热不允许覆盖已经交付的真实检测结果。
                return Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(frame.Prediction.Objects)));
            }

            string expected = Fingerprint();

            void Record(string phase)
            {
                if (Fingerprint() != expected || vm.HasResultCache || vm.CanSave)
                    throw new InvalidOperationException("预热改变了真实结果或创建了保存缓存。");
                rows.Add(new
                {
                    phase,
                    vm.ImageResponseMs,
                    vm.WarmupWaitMs,
                    vm.WarmupPulses,
                    timing = vm.Frame!.Prediction.Timing,
                    resultHash = Fingerprint()
                });
            }

            Record("first");
            // 先走过真实绘图、WPF 和 C# JIT 路径，再比较后续等待后的响应。
            for (int i = 0; i < 5; i++)
                await vm.ProcessImageSampleAsync(args[2]);
            for (int i = 0; i < 3; i++)
            {
                await Task.Delay(10000);
                await vm.ProcessImageSampleAsync(args[2]);
                Record($"idle10s-{i + 1}");
            }

            System.Windows.Input.CommandManager.InvalidateRequerySuggested();
            await Dispatcher.InvokeAsync(() => { }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
            SavePreview(window, args[3]);
            File.WriteAllText(args[3] + ".json", JsonSerializer.Serialize(new
            {
                passed = true,
                manifest = args[1],
                vm.EnableLowLatency,
                rows,
                measurement = "Release/offscreen WPF. Response includes warmup join, old-result cleanup, decode, SDK, draw and UI handoff; excludes file dialog and model load. No save cache."
            }, new JsonSerializerOptions { WriteIndented = true }));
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

    /// <summary>真实模型的开关、输入失败、换模失败/成功、空闲转视频和退出检查；不参与性能统计。</summary>
    private async Task RunWarmupLifecycleChecksAsync(string[] args)
    {
        ShutdownMode = ShutdownMode.OnExplicitShutdown;
        MainViewModel? vm = null;
        int code = 0, checks = 0;

        void Check(bool value, string reason)
        {
            if (!value)
                throw new InvalidOperationException(reason);
            checks++;
        }

        try
        {
            var window = new MainWindow();
            MainWindow = window;
            vm = (MainViewModel)window.DataContext;
            vm.EnableResultSaving = false;
            await vm.LoadSampleAsync(args[1], args[2]);
            await Task.Delay(300);
            Check(vm.WarmupPulses > 0, "加载并处理后应开始空闲预热。");
            var savedFrame = vm.Frame;
            vm.EnableLowLatency = false;
            // 已提交的一轮可以正常完成；稳定后再观察是否仍然提交新调用。
            await Task.Delay(300);
            long disabledPulses = vm.WarmupPulses;
            await Task.Delay(300);
            Check(vm.WarmupPulses == disabledPulses, "关闭后仍然提交了预热。");
            vm.EnableLowLatency = true;
            await Task.Delay(1200);
            Check(vm.WarmupPulses > disabledPulses && ReferenceEquals(vm.Frame, savedFrame), "重新开启未恢复或覆盖了真实画面。");

            try
            {
                await vm.ProcessImageSampleAsync(args[2] + ".missing");
                throw new InvalidOperationException("不存在的输入应报错。");
            }
            catch (FileNotFoundException)
            {
                Check(vm.CanChange, "输入失败后未恢复界面。");
            }
            await vm.ProcessImageSampleAsync(args[2]);
            Check(vm.Frame is not null && !vm.HasResultCache, "输入失败后不能恢复推理。");

            var selection = vm.SelectedModel;
            savedFrame = vm.Frame;
            vm.SelectedModel = new ModelChoice("故障验证", args[1] + ".missing");
            vm.LoadCommand.Execute(null); // 复用真实 GuardAsync：失败时保留旧模型并恢复后台任务。
            using (var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(10)))
                while (!vm.CanChange)
                    await Task.Delay(10, timeout.Token);
            Check(vm.Status.StartsWith("操作失败：", StringComparison.Ordinal) && ReferenceEquals(vm.Frame, savedFrame),
                "换模失败应保留旧显示并报告错误。");
            vm.SelectedModel = selection;
            await vm.ProcessImageSampleAsync(args[2]);
            Check(vm.Frame is not null, "换模失败损坏了旧模型。");
            await vm.LoadSampleAsync(args[1], args[2]);
            await Task.Delay(300);
            Check(vm.WarmupPulses > 0, "换模成功后新实例未恢复空闲预热。");

            long? videoPulses = null;
            int frames = 0;

            void DuringVideo(object? sender, System.ComponentModel.PropertyChangedEventArgs change)
            {
                if (change.PropertyName != nameof(vm.Frame) || vm.Frame is null)
                    return;
                videoPulses ??= vm.WarmupPulses;
                Check(videoPulses.Value == vm.WarmupPulses, "视频处理中仍然提交了后台预热。");
                frames++;
            }

            vm.PropertyChanged += DuringVideo;
            try
            {
                await vm.ProcessVideoOnLoadedModelAsync(args[3], 17);
            }
            finally
            {
                vm.PropertyChanged -= DuringVideo;
            }
            Check(frames == 17 && vm.VideoFrames == 17, "视频未完整交付 17 帧。");
            await Task.Delay(300);
            Check(vm.WarmupPulses > videoPulses, "视频结束后没有恢复预热。");
            await vm.ProcessImageSampleAsync(args[2]);
            Check(vm.ImageResponseMs > 0 && vm.VideoFrames == 0, "视频转图片没有重置统计。");
            System.Windows.Input.CommandManager.InvalidateRequerySuggested();
            await Dispatcher.InvokeAsync(() => { }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
            SavePreview(window, args[4]);
            await vm.ShutdownAsync();
            Check(!vm.CanChange && !vm.HasResultCache, "退出应停止工作并清理缓存。");
            File.WriteAllText(args[4] + ".json", JsonSerializer.Serialize(new { passed = true, checks, frames }));
        }
        catch (Exception ex)
        {
            code = 1;
            File.WriteAllText(args[4] + ".error.txt", ex.ToString());
        }
        finally
        {
            if (vm is not null)
                await vm.ShutdownAsync();
        }

        Shutdown(code);
    }
}
