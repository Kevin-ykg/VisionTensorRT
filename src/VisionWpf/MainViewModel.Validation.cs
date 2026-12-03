using System.ComponentModel;
using System.IO;

namespace VisionWpf;

/// <summary>无需对话框的真实流程验证入口；测试复用生产解码、推理及保存路径。</summary>
public sealed partial class MainViewModel
{
    /// <summary>无需文件对话框的真实图片回归入口；仍走模型加载、C++ 推理/绘图以及相同缓存逻辑。</summary>
    public async Task LoadSampleAsync(string manifest, string image)
    {
        SelectModel(manifest);
        await LoadAsync();
        await ProcessImageSampleAsync(image);
    }

    internal async Task LoadImageTestModelAsync(string manifest)
    {
        SelectModel(manifest);
        try
        {
            await LoadAsync();
        }
        finally
        {
            SetBusy(false);
        }
    }

    internal Task OpenImageForTestAsync(string path) => GuardAsync(() => StartMediaAsync(path, false));

    internal Task RetryImageForTestAsync() => GuardAsync(() => StartMediaAsync(currentImagePath!, false));

    internal VisionSdk.BgrImage RenderDenseImageForTest()
    {
        using var image = new OpenCvSharp.Mat(120, 120, OpenCvSharp.MatType.CV_8UC3, OpenCvSharp.Scalar.All(0));
        var objects = Enumerable.Range(0, 1001).Select(i =>
            new VisionSdk.VisionObject(0, "目标", .9f, i < 1000 ? 15 : 85, i < 1000 ? 18 : 100,
                10, 10, 0, [], model!.Contract.Task == "segment"
                    ? new(i < 1000 ? 21 : 91, 108, 1, 1, [255]) : null)).ToArray();
        var prediction = new VisionSdk.Prediction(objects, new(0, 0, 0, 0, 0));
        return model!.GenerateImageGrouped(image.Data, image.Width, image.Height, (int)image.Step(), prediction);
    }

    /// <summary>自动回归入口，复用实际视频处理循环；不弹出文件选择框。</summary>
    /// <remarks>允许指定 batch、帧数或交付到第几帧时取消，验证尾批和停止收尾；不模拟推理结果。</remarks>
    internal async Task LoadVideoSampleAsync(string manifest, string video, int frames, int? batchSize = null, int? stopAfterFrames = null)
    {
        SelectModel(manifest);
        await LoadAsync();
        if (batchSize.HasValue)
        {
            if (!BatchSizes.Contains(batchSize.Value))
                throw new ArgumentOutOfRangeException(nameof(batchSize));
            SelectedBatchSize = batchSize.Value;
        }

        SourceName = Path.GetFileName(video);
        bool retainResults = EnableResultSaving;
        using var stop = new CancellationTokenSource();
        int delivered = 0;

        // 回归通过真实交付事件取消，验证停止后的编码器/JSON 收尾，无需依赖机器速度定时。
        void OnFrameDelivered(object? sender, PropertyChangedEventArgs e)
        {
            if (e.PropertyName == nameof(Frame) && ++delivered == stopAfterFrames)
                stop.Cancel();
        }

        PropertyChanged += OnFrameDelivered;
        try
        {
            await Task.Run(
                () => ProcessVideoAsync(video, model!, new(), stop.Token, SelectedBatchSize, retainResults, frames));
        }
        catch (OperationCanceledException) when (stopAfterFrames.HasValue && stop.IsCancellationRequested)
        {
        }
        finally
        {
            PropertyChanged -= OnFrameDelivered;
            SetBusy(false);
        }

        Status = retainResults
            ? "视频处理完成。FPS 包含解码、推理、绘图、UI 交付和缓存收尾。"
            : "视频处理完成（仅预览），未生成可保存的缓存。";
    }
}
