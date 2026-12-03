using System.IO;
using System.Text.Json;
using OpenCvSharp;
using VisionSdk;

namespace VisionWpf;

/// <summary>
/// 一次输入的结果缓存。单图由处理线程写入，视频由唯一后台消费者顺序写入；Finish 后才允许复制保存。
/// 视频和 JSON 逐帧写盘，不把整段视频/掩膜留在内存；只记录真实帧，不记录 batch 补图。
/// WPF 的缩放、拖动及屏幕分辨率不参与这里的编码。
/// </summary>
internal sealed partial class ResultSession : IDisposable
{
    private readonly string directory;
    private readonly ImageTileSummary? tiles;
    private FileStream? jsonFile;
    private Utf8JsonWriter? json;
    private VideoWriter? video;
    private BgrImage? pendingImage;
    private bool finished, appendFailed;
    // width/height 是原图像素；encoded 尺寸只为 MP4 在右/下补齐到偶数，不改变 JSON 坐标。
    private int width, height, encodedWidth, encodedHeight;

    public bool IsVideo { get; }

    public string SourcePath { get; }

    public string MediaPath { get; }

    public string JsonPath { get; }

    public double PlaybackFps { get; }

    public bool UsedFallbackFps { get; }

    public long FrameCount { get; private set; }

    public string Completion { get; private set; } = "processing";

    public bool IsReady { get; private set; }

    public string Extension => IsVideo ? ".mp4" : ".png";

    /// <summary>创建独占缓存目录并写入结果格式、模型和参数快照；视频 FPS 无效时采用 25 并记录回退标记。</summary>
    public ResultSession(
        string cacheRoot,
        string sourcePath,
        bool isVideo,
        ModelContract model,
        InferenceOptions options,
        double sourceFps = 0,
        ImageTileSummary? tiles = null)
    {
        SourcePath = Path.GetFullPath(sourcePath);
        this.tiles = tiles;
        IsVideo = isVideo;
        UsedFallbackFps = isVideo && (!double.IsFinite(sourceFps) || sourceFps <= 0);
        PlaybackFps = isVideo ? UsedFallbackFps ? 25 : sourceFps : 0;
        directory = Path.Combine(cacheRoot, Guid.NewGuid().ToString("N"));
        MediaPath = Path.Combine(directory, "annotated" + Extension);
        JsonPath = Path.Combine(directory, "results.json");
        try
        {
            Directory.CreateDirectory(directory);
            BeginJson(model, options);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>顺序写入一张真实帧；媒体使用完整标注图，JSON 显式选择字段以省略掩膜，失败后禁止继续导出。</summary>
    public void Append(BgrImage image, Prediction prediction, int batchIndex, int submittedBatch, int validImages)
    {
        if (finished || json is null || appendFailed)
            throw new InvalidOperationException("结果缓存已关闭或写入失败。");
        try
        {
            if (!IsVideo && FrameCount > 0)
                throw new InvalidOperationException("图片缓存只能写一帧。");
            // Mat(Array) 在生命周期内固定托管像素，step 保留 C++ 绘图返回的行填充。
            using var mat = new Mat(image.Height, image.Width, MatType.CV_8UC3, image.Pixels, image.Stride);
            if (FrameCount == 0)
            {
                width = image.Width;
                height = image.Height;
                encodedWidth = IsVideo ? (width + 1) & ~1 : width;
                encodedHeight = IsVideo ? (height + 1) & ~1 : height;
                if (IsVideo)
                {
                    video = new VideoWriter(
                        MediaPath,
                        VideoCaptureAPIs.FFMPEG,
                        FourCC.FromString("mp4v"),
                        PlaybackFps,
                        new Size(encodedWidth, encodedHeight));
                    if (!video.IsOpened())
                        throw new IOException("无法创建 MP4 缓存，请检查 OpenCV/FFmpeg 运行库及磁盘空间。");
                }
            }

            if (image.Width != width || image.Height != height)
                throw new InvalidDataException("视频帧尺寸发生变化，无法写入同一个 MP4。");
            if (IsVideo)
            {
                // 常见偶数尺寸直接编码，避免每帧不必要的整图复制；奇数尺寸仍只在右/下补黑边。
                if (width == encodedWidth && height == encodedHeight)
                    video!.Write(mat);
                else
                {
                    using var padded = new Mat();
                    Cv2.CopyMakeBorder(
                        mat,
                        padded,
                        0,
                        encodedHeight - height,
                        0,
                        encodedWidth - width,
                        BorderTypes.Constant,
                        Scalar.Black);
                    video!.Write(padded);
                }
            }
            else if (tiles is not null)
            {
                // 切片结果保留独立标注像素，第一次另存为时再压缩 PNG。
                pendingImage = image;
            }
            else
            {
                WriteImage(mat);
            }

            AppendJson(prediction, batchIndex, submittedBatch, validImages);
            FrameCount++;
        }
        catch
        {
            appendFailed = true;
            throw;
        }
    }

    /// <summary>关闭编码器后写最终状态；停止处理也可导出已完成帧，写盘失败的缓存不可导出。</summary>
    /// <remarks>完成后不再允许 Append；先关闭视频编码器，再封闭 JSON 和核对帧数，确保媒体与结构化结果对应。</remarks>
    public void Finish(string completion, string? error = null)
    {
        if (finished)
            return;
        finished = true;
        Completion = completion;
        try
        {
            video?.Dispose();
            video = null;
            if (appendFailed)
                return;
            FinishJson(completion, error);
            // VideoWriter.Write 没有成功返回值，结束后核对容器帧数，防止静默丢帧。
            if (IsVideo && FrameCount > 0)
            {
                using var check = new VideoCapture(MediaPath);
                if (!check.IsOpened() ||
                    check.FrameCount != FrameCount ||
                    check.FrameWidth != encodedWidth ||
                    check.FrameHeight != encodedHeight)
                    throw new IOException("视频缓存校验失败（帧数或尺寸不符），结果未开放保存。");
            }

            IsReady = FrameCount > 0;
        }
        finally
        {
            json?.Dispose();
            json = null;
            jsonFile?.Dispose();
            jsonFile = null;
        }
    }

    /// <summary>校验扩展名、就绪状态和输入路径保护，再复制已完成缓存；不会重新推理或截取当前预览。</summary>
    public void Export(string destination, bool overwrite)
    {
        if (!IsReady)
            throw new InvalidOperationException("请等待推理和结果缓存完成后再保存。");
        string path = Path.GetFullPath(destination);
        if (!string.Equals(Path.GetExtension(path), Extension, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException($"当前结果只能保存为 {Extension}。");
        string[] protectedPaths = [SourcePath, MediaPath, JsonPath];
        foreach (string target in new[] { path, path + ".json" })
        {
            if (protectedPaths.Any(candidate => string.Equals(candidate, target, StringComparison.OrdinalIgnoreCase)))
                throw new IOException("保存位置不能覆盖输入素材或内部结果缓存，请另选文件名。");
        }

        if (pendingImage is { } image)
        {
            using var mat = new Mat(image.Height, image.Width, MatType.CV_8UC3, image.Pixels, image.Stride);
            WriteImage(mat);
            pendingImage = null;
        }
        ResultFileExport.CopyPair(MediaPath, JsonPath, path, overwrite);
    }

    private void WriteImage(Mat mat)
    {
        // ImEncode + .NET 文件 API 支持中文路径，PNG 无损保留原图尺寸。
        if (!Cv2.ImEncode(".png", mat, out byte[] bytes))
            throw new IOException("PNG 编码失败。");
        File.WriteAllBytes(MediaPath, bytes);
    }

    /// <summary>关闭仍存活的文件/编码器，只删除本实例创建的文件；外部占用导致的清理失败不阻止退出。</summary>
    public void Dispose()
    {
        IsReady = false;
        pendingImage = null;
        video?.Dispose();
        video = null;
        json?.Dispose();
        json = null;
        jsonFile?.Dispose();
        jsonFile = null;
        // 只删除本实例创建的两个文件与空目录，不递归清理任何外部路径。
        try
        {
            File.Delete(MediaPath);
            File.Delete(JsonPath);
            if (Directory.Exists(directory))
                Directory.Delete(directory);
        }
        catch (IOException)
        { /* 被外部占用的缓存可在退出后手动清理，不影响模型释放。 */
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
