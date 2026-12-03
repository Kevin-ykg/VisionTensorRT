namespace VisionWpf;

public partial class App
{
    /// <summary>只分发显式验证参数；返回 true 表示验证分支已负责应用关闭，普通启动不执行这些场景。</summary>
    private async Task<bool> TryRunValidationAsync(string[] args)
    {
        if (args.Length == 10 && args[0] == "--image-tiles-smoke")
        {
            await RunImageTileChecksAsync(args);
            return true;
        }

        if (args.Length == 5 && args[0] == "--image-latency-smoke")
        {
            await RunImageLatencyChecksAsync(args);
            return true;
        }

        if (args.Length == 5 && args[0] == "--warmup-lifecycle-smoke")
        {
            await RunWarmupLifecycleChecksAsync(args);
            return true;
        }

        // 保存回归使用实际 ViewModel、GPU、缓存及文件导出；不显示窗口或文件对话框。
        if ((args.Length == 4 &&
            args[0] == "--save-smoke") ||
            (args.Length == 6 &&
            args[0] is "--video-save-smoke" or "--stop-save-smoke"))
        {
            await RunSaveChecksAsync(args);
            return true;
        }

        if (args.Length == 2 && args[0] == "--design-smoke")
        {
            RunDesignChecks(args);
            return true;
        }

        // 从真实启动目录发现模型并加载默认项，覆盖“子目录模型没有出现在列表”的回归。
        if (args.Length == 3 && args[0] == "--catalog-smoke")
        {
            await RunCatalogChecksAsync(args);
            return true;
        }

        // 入口复用真实 SDK 与 ViewModel 路径，用离屏 PNG 检查布局、标注和视频统计。
        if ((args.Length == 4 &&
            args[0] is "--smoke" or "--video-smoke" or "--preview-smoke" or "--video-preview-smoke") ||
            (args.Length == 6 &&
            args[0] is "--video-smoke" or "--video-preview-smoke" or "--stop-preview-smoke"))
        {
            await RunPreviewChecksAsync(args);
            return true;
        }

        return false;
    }
}
