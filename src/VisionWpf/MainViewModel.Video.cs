using System.Diagnostics;
using System.IO;
using System.Windows;
using OpenCvSharp;
using VisionSdk;

namespace VisionWpf;

/// <summary>视频解码、批量调度和 FPS；每批一次 GPU 推理，编码队列排空后才完成。</summary>
public sealed partial class MainViewModel
{
    /// <summary>在换模型或新输入时清空视频统计，防止图片结果继续显示上一段视频的 FPS。</summary>
    private void ResetVideoStatistics()
    {
        ImageResponseMs = 0;
        VideoFrames = 0;
        VideoAverageFps = 0;
        VideoBatches = 0;
        LastBatchSize = 0;
        VideoFpsText = "视频 FPS：—";
        VideoProgressText = EnableResultSaving
            ? "含解码、推理、绘图、缓存收尾和 UI 交付"
            : "仅预览 · 含解码、推理、绘图和 UI 交付";
    }

    /// <summary>顺序批量推理/绘图，与单消费者编码并行；尾批不丢帧，关闭保存时不创建消费者。</summary>
    /// <remarks>停止只取消尚未接收的帧；finally 等待缓存排空并校验，完成前不会开放保存或释放会话。</remarks>
    private async Task ProcessVideoAsync(
        string path,
        VisionModel current,
        InferenceOptions opts,
        CancellationToken token,
        int batchSize,
        bool retainResults,
        int frameLimit = int.MaxValue)
    {
        using var capture = new VideoCapture(path);
        if (!capture.IsOpened())
            throw new InvalidDataException("无法打开视频。");
        BeginResult(path, true, current, opts, retainResults, capture.Fps);
        var session = resultSession;
        var writer = session is null ? null : new ResultFrameWriter(frame =>
            session.Append(frame.Image, frame.Prediction, frame.BatchIndex, frame.SubmittedBatch, frame.ValidImages));
        string completion = "completed";
        string? error = null;
        var meter = new VideoFrameRateMeter();
        long deliveredFrames = 0;
        // 从解码前计时；最终平均值包含队列排空、编码器关闭和容器校验，不把入队当作保存完成。
        var clock = Stopwatch.StartNew();
        try
        {
            while (!token.IsCancellationRequested && deliveredFrames < frameLimit)
            {
                var images = new List<Mat>();
                try
                {
                    // 读帧/限帧依据已交付数量；编码完成计数可能落后，不能用它决定继续读多少帧。
                    int requested = Math.Min(batchSize, checked((int)(frameLimit - deliveredFrames)));
                    for (int i = 0; i < requested && !token.IsCancellationRequested; ++i)
                    {
                        var image = new Mat();
                        if (!capture.Read(image) || image.Empty())
                        {
                            image.Dispose();
                            break;
                        }

                        images.Add(image);
                    }

                    token.ThrowIfCancellationRequested();
                    if (images.Count == 0)
                        break;
                    var prediction = PredictImages(images, current, opts);
                    VideoBatches++;
                    LastBatchSize = prediction.Results.Count;
                    for (int i = 0; i < images.Count; ++i)
                    {
                        await PresentResultAsync(
                            images[i],
                            current,
                            prediction.Results[i],
                            token,
                            prediction.Results.Count,
                            images.Count,
                            VideoBatches - 1,
                            writer);
                        deliveredFrames++;
                        long completedFrames = writer is null
                            ? deliveredFrames
                            : Math.Min(deliveredFrames, writer.WrittenFrames);
                        if (meter.UpdateCompleted(completedFrames, clock.Elapsed.TotalSeconds))
                            await Application.Current.Dispatcher.InvokeAsync(() => PublishVideoStatistics(meter, "处理中"));
                    }
                }
                finally
                {
                    foreach (var image in images)
                        image.Dispose();
                }
            }

            token.ThrowIfCancellationRequested();
            if (deliveredFrames >= frameLimit)
                completion = "limited";
        }
        catch (OperationCanceledException)
        {
            completion = "stopped";
            throw;
        }
        catch (Exception ex)
        {
            completion = "failed";
            error = ex.Message;
            throw;
        }
        finally
        {
            try
            {
                try
                {
                    if (writer is not null)
                        await writer.CompleteAsync();
                }
                catch (Exception ex)
                {
                    completion = "failed";
                    error = ex.Message;
                    throw;
                }
                finally
                {
                    // 编码失败也要关闭文件；ResultSession 会拒绝导出不完整的数据。
                    session?.Finish(completion, error);
                }
            }
            catch
            {
                completion = "failed";
                throw;
            }
            finally
            {
                long completedFrames = writer is null
                    ? deliveredFrames
                    : Math.Min(deliveredFrames, writer.WrittenFrames);
                meter.UpdateCompleted(completedFrames, clock.Elapsed.TotalSeconds);
                meter.Finish(clock.Elapsed.TotalSeconds);
                await Application.Current.Dispatcher.InvokeAsync(
                    () => PublishVideoStatistics(meter, completion == "stopped"
                        ? "已停止"
                        : completion == "failed" ? "失败" : "已结束"));
            }
        }

        if (deliveredFrames == 0)
            throw new InvalidDataException("视频中没有可解码的帧。");
    }

    /// <summary>把后台计时器的数值复制到 UI 属性；FPS 统计真实交付帧，不包括批量填充帧。</summary>
    private void PublishVideoStatistics(VideoFrameRateMeter meter, string state)
    {
        VideoFrames = meter.Frames;
        VideoAverageFps = meter.AverageFramesPerSecond;
        VideoFpsText = meter.Frames == 0 ? "视频 FPS：—" : $"视频 FPS：{meter.FramesPerSecond:F1}";
        VideoProgressText = $"{state} · {(currentResultSavingEnabled
            ? "含保存"
            : "仅预览")} · {meter.Frames} 帧 · 平均 {meter.AverageFramesPerSecond:F1} FPS";
    }
}
