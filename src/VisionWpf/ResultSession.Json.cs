using System.IO;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Unicode;
using VisionSdk;

namespace VisionWpf;

/// <summary>结果报告格式；仅由 ResultSession 的单一写入线程调用，不参与屏幕绘制。</summary>
internal sealed partial class ResultSession
{
    internal static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
        // 中文标签和路径直接写成 UTF-8，仍转义 JSON 控制字符与 HTML 敏感字符。
        Encoder = JavaScriptEncoder.Create(UnicodeRanges.All)
    };

    /// <summary>写会话头和参数快照；schema=2 不导出掩膜。文件由会话独占，Finish/Dispose 负责关闭。</summary>
    private void BeginJson(ModelContract model, InferenceOptions options)
    {
        jsonFile = new FileStream(JsonPath, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        // 使用外部 writer 时，缩进/编码由 writer 自身控制，不能只设置序列化选项。
        json = new Utf8JsonWriter(jsonFile, new JsonWriterOptions { Indented = true, Encoder = JsonOptions.Encoder });
        json.WriteStartObject();
        json.WriteNumber("schemaVersion", 2);
        json.WriteString("kind", IsVideo ? "video" : "image");
        json.WriteString("sourcePath", SourcePath);
        json.WriteString("createdUtc", DateTimeOffset.UtcNow);
        json.WriteString(
            "coordinateSystem",
            "original-image-pixels; boxes=centerXY/width/height; angle=radians; classification=no-box");
        json.WriteBoolean("includesMasks", false);
        json.WriteString(
            "timingScope",
            tiles is null
                ? "milliseconds per submitted batch; repeated in each frame of that batch; do not sum frame timings"
                : "milliseconds summed over actual inference batches; mergeMs reported separately in imageTiling");
        if (tiles is not null)
        {
            json.WritePropertyName("imageTiling");
            JsonSerializer.Serialize(json, tiles, JsonOptions);
        }
        json.WritePropertyName("model");
        JsonSerializer.Serialize(json, model, JsonOptions);
        json.WritePropertyName("inferenceOptions");
        JsonSerializer.Serialize(json, options, JsonOptions);
        json.WritePropertyName("renderOptions");
        JsonSerializer.Serialize(json, new RenderOptions(), JsonOptions);
        if (IsVideo)
        {
            json.WriteNumber("playbackFps", PlaybackFps);
            json.WriteBoolean("usedFallbackFps", UsedFallbackFps);
            json.WriteBoolean("hasAudio", false);
            json.WriteString("timestampBasis", "frameIndex/playbackFps; nominal constant frame rate, not source PTS");
        }

        json.WriteStartArray("frames");
    }

    /// <summary>媒体写入后才提交本帧 JSON；frameIndex 零基，时间单位毫秒，计时按整批重复记录。</summary>
    private void AppendJson(Prediction prediction, int batchIndex, int submittedBatch, int validImages)
    {
        // 导出对象显式列出保留字段，不序列化 Mask（含 ROI 和像素）。
        // 不改写 SDK 的 Prediction，屏幕显示及 PNG/MP4 仍使用完整分割标注。
        var exportPrediction = new
        {
            objects = prediction.Objects.Select(
                item => new
                {
                    item.ClassId,
                    item.Label,
                    item.Confidence,
                    item.CenterX,
                    item.CenterY,
                    item.Width,
                    item.Height,
                    item.Angle,
                    item.Keypoints
                }),
            prediction.Timing
        };
        if (tiles is not null)
            JsonSerializer.Serialize(json!, new { frameIndex = FrameCount, width, height, prediction = exportPrediction }, JsonOptions);
        else
            JsonSerializer.Serialize(
            json!,
            new
            {
                frameIndex = FrameCount,
                timestampMs = IsVideo ? (double?)(FrameCount * 1000 / PlaybackFps) : null,
                width,
                height,
                batchIndex,
                submittedBatch,
                validImages,
                prediction = exportPrediction
            },
            JsonOptions);
        json!.Flush();
    }

    /// <summary>编码器关闭后封闭 JSON；写入实际帧数和补边后的编码尺寸，不代表校验已经通过。</summary>
    private void FinishJson(string completion, string? error)
    {
        json!.WriteEndArray();
        json.WriteNumber("processedFrames", FrameCount);
        json.WriteNumber("encodedWidth", encodedWidth);
        json.WriteNumber("encodedHeight", encodedHeight);
        json.WriteString("completion", completion);
        if (error is not null)
            json.WriteString("error", error);
        json.WriteEndObject();
        json!.Flush();
        jsonFile!.Flush();
    }
}
