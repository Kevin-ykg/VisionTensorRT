using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using OpenCvSharp;
using VisionSdk;

namespace VisionWpf;

/// <summary>图像到 SDK 的桥接及结果显示；坐标保持原图像素，视口变换不进入导出。</summary>
public sealed partial class MainViewModel
{
    public DisplayFrame? Frame
    {
        get => frame;
        private set
        {
            frame = value;
            Changed();
            Changed(nameof(EmptyVisibility));
            Changed(nameof(PreprocessText));
            Changed(nameof(InferenceText));
            Changed(nameof(PostprocessText));
            Changed(nameof(TotalText));
            Changed(nameof(ResultTitle));
            Changed(nameof(ResultText));
            Changed(nameof(BatchTimingText));
            Changed(nameof(TimingScopeLabel));
        }
    }

    public Visibility EmptyVisibility => Frame is null ? Visibility.Visible : Visibility.Collapsed;

    public string PreprocessText => Frame is null ? "—" : $"{Frame.Prediction.Timing.PreprocessMs:F2} ms";

    public string InferenceText => Frame is null ? "—" : $"{Frame.Prediction.Timing.InferenceMs:F2} ms";

    public string PostprocessText => Frame is null ? "—" : $"{Frame.Prediction.Timing.PostprocessMs:F2} ms";

    public string TotalText => Frame is null ? "—" : $"{Frame.Prediction.Timing.SdkTotalMs:F2} ms";

    public string TimingScopeLabel => Frame?.Tiles is null ? "整批" : "各批合计";

    public string BatchTimingText => Frame is null
        ? "耗时按整批统计"
        : Frame.Tiles is { } tiles
            ? $"{Frame.Image.PixelWidth}×{Frame.Image.PixelHeight} · {tiles.Columns}×{tiles.Rows} · {tiles.TileCount} 片 · {tiles.BatchCount} 批"
                + $"\n批次耗时合计 · 跨片合并 {tiles.MergeMs:F2} ms"
                + (tiles.EndOverlapIncreases ? " · 末端重叠增大" : "")
                + (tiles.IncludedFullImage ? " · 含整图补检" : "")
                + (tiles.UsedOverview ? $" · 校准大目标 {tiles.ReconciledLargeObjects} 项" : "")
                + (tiles.TileBatchSize < tiles.RequestedBatchSize && tiles.TileCount > 1 ? $" · 实际 Batch 上限 {tiles.TileBatchSize}" : "")
            : $"整批 {Frame.BatchSize} 张 · 有效 {Frame.ValidImages} 张 · SDK 均摊 {Frame.Prediction.Timing.SdkTotalMs / Frame.ValidImages:F2} ms/张";

    public string ResultTitle => Frame is null ? "推理结果" : $"推理结果 · {Frame.Prediction.Objects.Count} 项";

    public string ResultText => Frame is null
        ? "框、分类置信度、掩膜和关键点会显示在图像上。"
        : string.Join(
            Environment.NewLine,
            Frame.Prediction.Objects.Take(30).Select(item => $"{item.Label}  {item.Confidence:P1}"));

    /// <summary>单图也走同一批量推理与显示路径；结束时关闭 JSON/PNG 缓存，使保存按钮获得完整结果。</summary>
    private async Task PresentAsync(
        Mat mat,
        VisionModel current,
        InferenceOptions opts,
        CancellationToken token,
        string path,
        bool retainResults)
    {
        BeginResult(path, false, current, opts, retainResults);
        string completion = "completed";
        string? error = null;
        try
        {
            token.ThrowIfCancellationRequested();
            var batch = PredictImages([mat], current, opts);
            await PresentResultAsync(mat, current, batch.Results[0], token, batch.Results.Count, 1, 0);
        }
        catch (Exception ex)
        {
            completion = ex is OperationCanceledException ? "stopped" : "failed";
            error = ex.Message;
            throw;
        }
        finally
        {
            resultSession?.Finish(completion, error);
        }
    }

    /// <summary>
    /// 将 Mat 借用为 BGR24 指针，按模型 min 补齐尾批并只执行一次 DetectBatch；
    /// 调用返回前输入必须保活。
    /// </summary>
    private static BatchPrediction PredictImages(IReadOnlyList<Mat> images, VisionModel current, InferenceOptions opts)
    {
        // 动态尾批按实际帧数执行；固定 engine 或 min>1 时重复末帧补齐最小数，显示只取真实帧。
        // SDK 不自动补图，因此所有补齐行为在应用层清晰可见，也适用于单张图片预览。
        int count = Math.Max(images.Count, current.Batch.Min);
        var views = Enumerable.Range(0, count).Select(i =>
        {
            var image = images[Math.Min(i, images.Count - 1)];
            return new BgrImageView(image.Data, image.Width, image.Height, checked((int)image.Step()));
        }).ToArray();
        return current.DetectBatch(views, opts);
    }

    /// <summary>
    /// 把 Prediction 与原图配对绘制；按保存开关提交独立像素给缓存，再冻结 BitmapSource 交给 Dispatcher。
    /// </summary>
    private async Task PresentResultAsync(
        Mat mat,
        VisionModel current,
        Prediction prediction,
        CancellationToken token,
        int batchSize,
        int validImages,
        int batchIndex,
        ResultFrameWriter? writer = null,
        ImageTileSummary? tiles = null)
    {
        token.ThrowIfCancellationRequested();
        // 每一项结果与对应原图配对；可视化仍在 C++ 的具体任务中执行。
        int stride = checked((int)mat.Step());
        var annotated = tiles is null
            ? current.GenerateImage(mat.Data, mat.Width, mat.Height, stride, prediction)
            : current.GenerateImageGrouped(mat.Data, mat.Width, mat.Height, stride, prediction, token);
        if (tiles is not null)
            token.ThrowIfCancellationRequested();
        // GenerateImage 返回独立托管像素；队列不借用 Mat，不调用模型，可与下一批推理并行。
        // 成功入队后不再检查用户取消，保证已接收帧仍会交付 UI；停止时统一排空已入队帧。
        if (writer is not null)
            await writer.EnqueueAsync(new ResultFrame(annotated, prediction, batchIndex, batchSize, validImages), token);
        else
            resultSession?.Append(annotated, prediction, batchIndex, batchSize, validImages);
        var bitmap = BitmapSource.Create(
            annotated.Width,
            annotated.Height,
            96,
            96,
            PixelFormats.Bgr24,
            null,
            annotated.Pixels,
            annotated.Stride);
        bitmap.Freeze();
        var display = new DisplayFrame(bitmap, prediction, batchSize, validImages, tiles);
        if (tiles is not null)
        {
            token.ThrowIfCancellationRequested();
            resultSession?.Finish("completed");
        }
        // 等待本帧交付 UI 后再读取下一帧，避免累积队列；BitmapSource 已冻结，可跨线程传递。
        await Application.Current.Dispatcher.InvokeAsync(() =>
        {
            if (tiles is not null)
                token.ThrowIfCancellationRequested();
            Frame = display;
        });
    }
}
