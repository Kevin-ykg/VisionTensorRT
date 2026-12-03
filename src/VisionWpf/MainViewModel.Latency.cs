using System.Diagnostics;
using System.IO;
using System.Windows;
using OpenCvSharp;
using VisionSdk;

namespace VisionWpf;

/// <summary>单图响应与空闲预热策略；只做应用调度，不修改五类任务算法或 GPU 全局电源设置。</summary>
public sealed partial class MainViewModel
{
    private IdleInferenceWarmup? idleWarmup;
    private bool enableLowLatency = true;
    private bool shuttingDown;
    private string? warmupFailure;

    /// <summary>默认优先交互响应。持续预热会增加空闲功耗；调试算法断点时可关闭。</summary>
    public bool EnableLowLatency
    {
        get => enableLowLatency;
        set
        {
            if (!CanChange || enableLowLatency == value)
                return;
            enableLowLatency = value;
            idleWarmup?.SetEnabled(value);
            Changed();
            Changed(nameof(LowLatencyHint));
        }
    }

    public string LowLatencyHint => warmupFailure is not null
        ? "后台预热已停止：" + warmupFailure + "；正常推理仍可尝试，重新加载模型可重试预热。"
        : EnableLowLatency
        ? "空闲时持续预热以降低下一张图片的延迟，会增加 GPU 占用、功耗和温度。图片/视频处理时暂停；关闭可节能或调试算法。"
        : "仅加载时预热；长时间等待选图后 GPU 可能降频，下一张图片可能较慢。";

    internal double ImageResponseMs { get; private set; }

    internal double WarmupWaitMs { get; private set; }

    internal long WarmupPulses => idleWarmup?.CompletedPulses ?? 0;

    /// <summary>单图使用 Min batch（通常 1），避免用 Opt=4 预热后首张又切回 B=1。</summary>
    private static BgrImage[] CreateWarmupImages(VisionModel instance, int batch)
    {
        var c = instance.Contract;
        var blank = new BgrImage(new byte[checked(c.Width * c.Height * 3)], c.Width, c.Height, checked(c.Width * 3));
        return Enumerable.Repeat(blank, batch).ToArray();
    }

    /// <summary>首次加载做有时限的连续升温；持续低延迟模式下至少预热 1 秒，关闭则保持 3 次初始化预热。</summary>
    private static void WarmupLoadedModel(VisionModel instance, bool lowLatency)
    {
        var images = CreateWarmupImages(instance, lowLatency ? instance.Batch.Min : instance.Batch.Opt);
        var timer = Stopwatch.StartNew();
        int count = 0;
        do
        {
            instance.DetectBatch(images);
            count++;
        }
        while (count < 3 || (lowLatency && timer.ElapsedMilliseconds < 1000));
    }

    /// <summary>成功换模后创建暂停的预热器；只复用该实例和输入缓冲，不生成图像、缓存或显示结果。</summary>
    private void InstallIdleWarmup(VisionModel instance)
    {
        warmupFailure = null;
        Changed(nameof(LowLatencyHint));
        var images = CreateWarmupImages(instance, instance.Batch.Min);
        var options = new InferenceOptions(.99f, .45f, false, 1);
        idleWarmup = new IdleInferenceWarmup(() => instance.DetectBatch(images, options), EnableLowLatency, ex =>
        {
            // 故障可见，但不能从线程池直接修改绑定。旧模型的延迟通知不覆盖新模型状态。
            Application.Current.Dispatcher.BeginInvoke(new Action(() =>
            {
                if (shuttingDown || !ReferenceEquals(model, instance))
                    return;
                warmupFailure = ex.Message;
                Changed(nameof(LowLatencyHint));
                Status = "后台预热已停止：" + ex.Message + "；可重新加载模型。";
            }));
        });
    }

    /// <summary>所有真实输入共用的入口：从确认文件起计时，包含暂停等待、清理、解码、推理、绘图、缓存和 UI 交付。</summary>
    private async Task ProcessMediaFileAsync(string path, bool video, CancellationToken token, int frameLimit = int.MaxValue)
    {
        var response = Stopwatch.StartNew();
        var tileSettings = video ? null : SnapshotImageTileSettings();
        SetBusy(true); // 先阻止新的后台提交，再等待已在途的一轮；不靠 SDK 锁把等待藏起来。
        var waiting = Stopwatch.StartNew();
        if (idleWarmup is not null)
            await idleWarmup.WaitForIdleAsync();
        WarmupWaitMs = waiting.Elapsed.TotalMilliseconds;
        SourceName = Path.GetFileName(path);
        ClearResult();
        Frame = null;
        ResetVideoStatistics();
        var current = model ?? throw new InvalidOperationException("请先加载模型。");
        var options = new InferenceOptions((float)Confidence, (float)IoU, false, current.Contract.Task == "classify" ? 5 : 100);
        int batchSize = SelectedBatchSize;
        bool retainResults = EnableResultSaving;
        await Task.Run(async () =>
        {
            if (video)
            {
                await ProcessVideoAsync(path, current, options, token, batchSize, retainResults, frameLimit);
                return;
            }

            using var image = Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
            if (image.Empty())
                throw new InvalidDataException("无法解码图片。");
            if (tileSettings is null)
                await PresentAsync(image, current, options, token, path, retainResults);
            else
                await PresentTiledImageAsync(image, current, options, token, path, retainResults, tileSettings, batchSize);
        }, token);
        if (!video)
        {
            ImageResponseMs = response.Elapsed.TotalMilliseconds;
            VideoFpsText = $"单图响应：{ImageResponseMs:F2} ms";
            VideoProgressText = retainResults
                ? "含等待、解码、推理、绘图、缓存和 UI 交付"
                : "仅预览 · 含等待、解码、推理、绘图和 UI 交付";
        }

        Status = !retainResults
            ? "处理完成（仅预览）。如需保存，请开启“保留结果用于保存”后重新处理。"
            : video ? "视频处理完成，可保存 MP4 和逐帧 JSON。" : "图片处理完成，可保存 PNG 和 JSON。";
        if (!video && Frame?.Tiles is { InputsAtDetectionLimit: > 0 } summary)
            Status += $" 有 {summary.InputsAtDetectionLimit} 个图像输入达到每图 {options.MaxDetections} 项上限，可能还有目标。";
    }

    /// <summary>不重新加载模型的重复单图验证入口；与“打开图片”调用同一处理函数。</summary>
    internal async Task ProcessImageSampleAsync(string path)
    {
        try
        {
            await ProcessMediaFileAsync(path, false, CancellationToken.None);
        }
        finally
        {
            SetBusy(false);
        }
    }

    /// <summary>同一已加载实例从空闲转入视频的回归入口，用于验证预热器确实暂停。</summary>
    internal async Task ProcessVideoOnLoadedModelAsync(string path, int frameLimit)
    {
        try
        {
            await ProcessMediaFileAsync(path, true, CancellationToken.None, frameLimit);
        }
        finally
        {
            SetBusy(false);
        }
    }
}
