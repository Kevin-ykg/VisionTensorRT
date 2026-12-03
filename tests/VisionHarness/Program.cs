using System.Diagnostics;
using System.Text.Json;
using OpenCvSharp;
using VisionSdk;

if (args.Length < 3)
{
    Console.WriteLine("VisionHarness <project-root> <manifest.json> <image-or-video> [iterations=30] [video-frames=30]");
    return 2;
}

var root = Path.GetFullPath(args[0]);
var manifest = Path.GetFullPath(args[1]);
var media = Path.GetFullPath(args[2]);
int iterations = args.Length > 3 ? int.Parse(args[3]) : 30,
    frameLimit = args.Length > 4 ? int.Parse(args[4]) : 30;
var runtime = RuntimeSettings.Load(Path.Combine(root, "local.settings.json"));
var contract = ModelContract.Load(manifest);
var output = Path.Combine(
    Environment.GetEnvironmentVariable("VISION_VALIDATION_OUTPUT") ?? Path.Combine(root, "artifacts", "validation"),
    Path.GetFileNameWithoutExtension(manifest) + "-" + Path.GetFileNameWithoutExtension(media));
Directory.CreateDirectory(output);
var loadTimer = Stopwatch.StartNew();
using var model = VisionModel.Open(manifest, runtime);
double loadMs = loadTimer.Elapsed.TotalMilliseconds;
var opts = new InferenceOptions(contract.Task == "classify" ? .01f : .25f, .45f, false, contract.Task == "classify" ? 5 : 100);
bool video = new[]
{
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}.Contains(Path.GetExtension(media).ToLowerInvariant());
var timings = new List<Timing>();
Prediction? last = null;
using var image = new Mat();
if (video)
{
    using var capture = new VideoCapture(media);
    if (!capture.IsOpened())
        throw new Exception("Video cannot be opened");
    if (!capture.Read(image))
        throw new Exception("Empty video");
}
else
{
    using var decoded = Cv2.ImDecode(File.ReadAllBytes(media), ImreadModes.Color);
    decoded.CopyTo(image);
}

if (image.Empty())
    throw new Exception("Empty image");
for (int i = 0; i < 5; i++)
    model.Predict(image.Data, image.Width, image.Height, (int)image.Step(), opts);
if (video)
{
    using var capture = new VideoCapture(media);
    int i = 0;
    while (i < frameLimit && capture.Read(image) && !image.Empty())
    {
        last = model.Predict(image.Data, image.Width, image.Height, (int)image.Step(), opts);
        timings.Add(last.Timing);
        i++;
    }
}
else
{
    for (int i = 0; i < iterations; i++)
    {
        last = model.Predict(image.Data, image.Width, image.Height, (int)image.Step(), opts);
        timings.Add(last.Timing);
    }
}

if (last == null)
    throw new Exception("No frames processed");
model.DumpTensors(output);
Cv2.ImEncode(".png", image, out var sourcePng);
File.WriteAllBytes(Path.Combine(output, "input.png"), sourcePng);
// 算法可视化由原生任务提供，测试程序仅编码保存。
var renderTimer = Stopwatch.StartNew();
var rendered = model.GenerateImage(image.Data, image.Width, image.Height, (int)image.Step(), last);
double renderMs = renderTimer.Elapsed.TotalMilliseconds;
using (var overlay = new Mat(rendered.Height, rendered.Width, MatType.CV_8UC3, rendered.Pixels, rendered.Stride))
{
    Cv2.ImEncode(".png", overlay, out var annotated);
    File.WriteAllBytes(Path.Combine(output, "overlay.png"), annotated);
}

var items = new List<object>();
int index = 0;
foreach (var obj in last.Objects)
{
    string? maskFile = null;
    if (obj.Mask is { } mask)
    {
        using var maskMat = new Mat(mask.Height, mask.Width, MatType.CV_8UC1, mask.Pixels);
        Cv2.ImEncode(".png", maskMat, out var png);
        maskFile = $"mask-{index}.png";
        File.WriteAllBytes(Path.Combine(output, maskFile), png);
    }

    items.Add(
        new
        {
            obj.ClassId,
            obj.Label,
            obj.Confidence,
            obj.CenterX,
            obj.CenterY,
            obj.Width,
            obj.Height,
            obj.Angle,
            obj.Keypoints,
            Mask = obj.Mask == null ? null : new
            {
                obj.Mask.X,
                obj.Mask.Y,
                obj.Mask.Width,
                obj.Mask.Height,
                File = maskFile,
                Area = obj.Mask.Pixels.Count(p => p != 0)
            }
        });
    index++;
}

RenderingChecks.Run(model, image, last, opts, output);

// 对已预热的测量样本排序取分位数，用于报告 P50/P95 而非单次冷启动耗时。
double Percentile(IEnumerable<double> xs, double p)
{
    var sorted = xs.OrderBy(x => x).ToArray();
    return sorted[(int)Math.Ceiling(p * (sorted.Length - 1))];
}

var summary = new
{
    Model = contract.Name,
    contract.Task,
    contract.Precision,
    Media = media,
    Frames = timings.Count,
    Width = image.Width,
    Height = image.Height,
    LoadMs = loadMs,
    RenderMs = renderMs,
    Timing = new
    {
        GpuInferenceP50 = Percentile(timings.Select(x => x.InferenceMs), .5),
        GpuInferenceP95 = Percentile(timings.Select(x => x.InferenceMs), .95),
        SdkP50 = Percentile(timings.Select(x => x.SdkTotalMs), .5),
        SdkP95 = Percentile(timings.Select(x => x.SdkTotalMs), .95),
        PreprocessP50 = Percentile(timings.Select(x => x.PreprocessMs), .5),
        PostprocessP50 = Percentile(timings.Select(x => x.PostprocessMs), .5)
    },
    Objects = items
};
File.WriteAllText(Path.Combine(output, "result.json"), JsonSerializer.Serialize(summary, ModelContract.JsonOptions));
// Exercise error recovery, stable ownership, and serialized concurrent access.
try
{
    model.Predict(new byte[3], 10, 10, 30);
    throw new Exception("Short buffer accepted");
}
catch (ArgumentException)
{
}

try
{
    model.Predict(image.Data, image.Width, image.Height, (int)image.Step(), opts with
    {
        Confidence = float.NaN
    });
    throw new Exception("NaN accepted");
}
catch (InvalidOperationException)
{
}

var expected = last.Objects.Count;
await Task.WhenAll(Enumerable.Range(0, 4).Select(_ => Task.Run(() =>
{
    var p = model.Predict(image.Data, image.Width, image.Height, (int)image.Step(), opts);
    if (p.Objects.Count != expected)
        throw new Exception("Concurrent result mismatch");
})));
model.Dispose();
try
{
    model.GenerateImage(image.Data, image.Width, image.Height, (int)image.Step(), last);
    throw new Exception("Disposed render accepted");
}
catch (ObjectDisposedException)
{
}

try
{
    model.Predict(image.Data, image.Width, image.Height, (int)image.Step());
    throw new Exception("Disposed model accepted");
}
catch (ObjectDisposedException)
{
}

Console.WriteLine(
    JsonSerializer.Serialize(
    new
    {
        Output = output,
        summary.Timing,
        Count = expected,
        Checks = "buffer,threshold,recovery,concurrency,dispose passed"
    }));
return 0;
