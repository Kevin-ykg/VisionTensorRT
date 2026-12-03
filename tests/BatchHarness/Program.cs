using System.Diagnostics;
using System.Text.Json;
using OpenCvSharp;
using VisionSdk;

// 用真实模型验证跨 batch 切换、混合原图尺寸、结果归属和独立可视化。
// 参数：项目根目录、模型 JSON、输出目录；--benchmark 仅在完成正确性验证后启用。
string root = Path.GetFullPath(args[0]);
string manifest = Path.GetFullPath(args[1]);
string output = Path.GetFullPath(args[2]);
Directory.CreateDirectory(output);
var runtime = RuntimeSettings.Load(Path.Combine(root, "local.settings.json"));
using var model = VisionModel.Open(manifest, runtime);
string media = Path.GetFullPath(Path.Combine(root, "../UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"));
string file = model.Contract.Task switch
{
    "classify" => "分类测试香蕉.bmp",
    "obb" => "OBB测试飞机场2.bmp",
    _ => "bus.jpg"
};
// Mat 在整个验证期间保持存活；下面的 BgrImageView 不拥有像素，不能越过 using 范围缓存。
using var original = Cv2.ImDecode(File.ReadAllBytes(Path.Combine(media, file)), ImreadModes.Color);
using var resized = new Mat();
Cv2.Resize(original, resized, new Size(453, 317));
using var black = new Mat(223, 349, MatType.CV_8UC3, Scalar.All(0));
// ROI 的 Step 大于 Width*3，专门捕获把 stride 误当紧凑宽度的错误。
using var padded = new Mat(original.Height, original.Width + 17, MatType.CV_8UC3, Scalar.All(0));
using var roi = new Mat(padded, new Rect(0, 0, original.Width, original.Height));
original.CopyTo(roi);
var inputs = new[]
{
    original,
    resized,
    black,
    roi
};

// 仅借用 Mat 像素和真实行步长；所有 Mat 在测试调用期间保持存活。
BgrImageView View(Mat image) => new(image.Data, image.Width, image.Height, checked((int)image.Step()));
var views = inputs.Select(View).ToArray();
var options = new InferenceOptions(MaxDetections: model.Contract.Task == "classify" ? 5 : 100);
int assertions = 0;

// 断言同时计数，失败即终止用例，避免只生成报告却漏掉错误。
void Check(bool passed, string message)
{
    if (!passed)
        throw new InvalidOperationException(message);
    assertions++;
}

// 负例必须抛出指定类型；意外成功或其他异常都视为测试失败。
void Reject<T>(Action action)
    where T : Exception
{
    try
    {
        action();
    }
    catch (T)
    {
        assertions++;
        return;
    }

    throw new InvalidOperationException($"Expected {typeof(T).Name}");
}

// 把两个局部 ROI 放回原图坐标求 IoU，允许输出掩膜边界位置略有差异。
double MaskIoU(InstanceMask a, InstanceMask b)
{
    long intersection = 0, union = 0;
    int left = Math.Min(a.X, b.X), right = Math.Max(a.X + a.Width, b.X + b.Width);
    int top = Math.Min(a.Y, b.Y), bottom = Math.Max(a.Y + a.Height, b.Y + b.Height);

    // ROI 外视为背景，ROI 内使用局部行列索引读取二值掩膜。
    bool At(InstanceMask mask, int x, int y) => x >= mask.X &&
        x < mask.X + mask.Width &&
        y >= mask.Y &&
        y < mask.Y + mask.Height &&
        mask.Pixels[(y - mask.Y) * mask.Width + x - mask.X] != 0;
    for (int y = top; y < bottom; ++y)
        for (int x = left; x < right; ++x)
        {
            bool av = At(a, x, y), bv = At(b, x, y);
            if (av || bv)
                union++;
            if (av && bv)
                intersection++;
        }

    return union == 0 ? 1 : (double)intersection / union;
}

// 比较 batch 与单图参考的对象顺序、几何、关键点和掩膜，阈值兼顾 FP16 数值误差。
void Compare(Prediction a, Prediction b)
{
    Check(a.Objects.Count == b.Objects.Count, "Batch changed object count");
    for (int i = 0; i < a.Objects.Count; ++i)
    {
        var x = a.Objects[i];
        var y = b.Objects[i];
        Check(x.ClassId == y.ClassId, "Batch mixed class/order");
        Check(Math.Abs(x.Confidence - y.Confidence) <= 0.025, "Batch confidence mismatch");
        Check(
            new[] {
            Math.Abs(x.CenterX - y.CenterX),
            Math.Abs(x.CenterY - y.CenterY),
            Math.Abs(x.Width - y.Width),
            Math.Abs(x.Height - y.Height)
        }.Max() <= 2,
            "Batch geometry mismatch");
        Check(Math.Abs(x.Angle - y.Angle) < 0.01, "Batch OBB angle mismatch");
        Check(x.Keypoints.Count == y.Keypoints.Count, "Batch keypoint count mismatch");
        for (int k = 0; k < x.Keypoints.Count; ++k)
            Check(
                Math.Abs(x.Keypoints[k].X - y.Keypoints[k].X) <= 2 && Math.Abs(x.Keypoints[k].Y - y.Keypoints[k].Y) <= 2,
                "Batch keypoint coordinates mismatch");
        if (x.Mask is { } mask)
            Check(y.Mask != null && MaskIoU(mask, y.Mask) >= 0.97, "Batch mask mismatch");
    }
}

Reject<ArgumentOutOfRangeException>(() => model.DetectBatch(Array.Empty<BgrImageView>()));
Reject<ArgumentOutOfRangeException>(() => model.DetectBatch(Enumerable.Repeat(views[0], model.Batch.Max + 1).ToArray()));
var counts = new[]
{
    model.Batch.Min,
    Math.Min(2, model.Batch.Max),
    model.Batch.Max,
    Math.Min(3, model.Batch.Max),
    model.Batch.Min
}.Where(x => x >= model.Batch.Min).ToArray();
Prediction[]? baseline = model.Batch.Min == 1
    ? views.Select(x => model.Detect(x.Pixels, x.Width, x.Height, x.Stride, options))
    .ToArray()
    : null;
// 固定 B>1 / min>1 的模型用同权重的动态 B=1 engine 作参照，仍检查每张图的实际结果。
int referenceIndex = Array.IndexOf(args, "--reference");
if (referenceIndex >= 0)
{
    using var reference = VisionModel.Open(Path.GetFullPath(args[referenceIndex + 1]), runtime);
    baseline = views.Select(x => reference.Detect(x.Pixels, x.Width, x.Height, x.Stride, options)).ToArray();
}

var cases = new List<object>();
foreach (int count in counts)
{
    var batchViews = Enumerable.Range(0, count).Select(i => views[i % 4]).ToArray();
    var result = model.DetectBatch(batchViews, options);
    Check(
        result.Results.Count == count && result.EnqueueCount == 1,
        "Batch must execute once and return one result per image");
    if (count == model.Batch.Max)
        model.DumpTensors(Path.Combine(output, $"tensors-b{count}"));
    for (int i = 0; i < count; ++i)
    {
        if (baseline is not null)
            Compare(baseline[i % 4], result.Results[i]);
        var mat = inputs[i % 4];
        var annotated = model.GenerateImage(mat.Data, mat.Width, mat.Height, checked((int)mat.Step()), result.Results[i]);
        using var rendered = new Mat(annotated.Height, annotated.Width, MatType.CV_8UC3, annotated.Pixels, annotated.Stride);
        Cv2.ImEncode(".png", rendered, out var png);
        File.WriteAllBytes(Path.Combine(output, $"batch-{count}-image-{i}.png"), png);
    }

    cases.Add(
        new
        {
            batch = count,
            resultCounts = result.Results.Select(x => x.Objects.Count).ToArray(),
            result.EnqueueCount
        });
}

// 手工修改 JSON profile 不能改变 engine 能力；失败的构造也必须释放已创建的原生句柄。
var wrongContract = model.Contract with
{
    SchemaVersion = 2,
    Engine = Path.GetFullPath(model.Contract.Engine, Path.GetDirectoryName(manifest)!),
    Batch = new(1, 1, 64, true)
};
string wrongManifest = Path.Combine(output, "mismatched-profile.json");
File.WriteAllText(wrongManifest, JsonSerializer.Serialize(wrongContract, ModelContract.JsonOptions));
Reject<InvalidDataException>(() =>
{
    using var invalid = VisionModel.Open(wrongManifest, runtime);
});
var bad = Enumerable.Repeat(views[0], model.Batch.Min).ToArray();
bad[0] = new(IntPtr.Zero, original.Width, original.Height, checked((int)original.Step()));
Reject<ArgumentException>(() => model.DetectBatch(bad));
var good = Enumerable.Repeat(views[0], model.Batch.Min).ToArray();
Reject<InvalidOperationException>(() => model.DetectBatch(good, options with { Confidence = float.NaN }));
if (model.Batch.Min > 1)
    Reject<ArgumentOutOfRangeException>(() => model.Detect(original.Data, original.Width, original.Height, checked((int)original.Step())));
Check(model.DetectBatch(good).Results.Count == good.Length, "Error recovery failed");
// 托管重载固定数组、同实例并发与后续调用后的旧结果有效期。
var pixelCopy = new byte[original.Width * original.Height * 3];
System.Runtime.InteropServices.Marshal.Copy(original.Data, pixelCopy, 0, pixelCopy.Length);
var owned = new BgrImage(pixelCopy, original.Width, original.Height, original.Width * 3);
var saved = model.DetectBatch(Enumerable.Repeat(owned, model.Batch.Min).ToArray(), options);
Parallel.For(0, 4, _ => model.DetectBatch(good, options));
Check(
    model.GenerateImage(owned.Pixels, owned.Width, owned.Height, owned.Stride, saved.Results[0]).Width == owned.Width,
    "Saved result rendering failed");
model.DumpTensors(output);
var timings = new List<object>();
if (args.Contains("--benchmark"))
{
    foreach (int count in new[]
    {
        1,
        2,
        4,
        8,
        16,
        32,
        64
    }.Where(x => x >= model.Batch.Min && x <= model.Batch.Max))
    {
        var group = Enumerable.Repeat(views[0], count).ToArray();
        for (int warm = 0; warm < 10; ++warm)
            model.DetectBatch(group, options);
        var totals = new List<double>();
        var gpu = new List<double>();
        for (int iteration = 0; iteration < 50; ++iteration)
        {
            var result = model.DetectBatch(group, options);
            totals.Add(result.Timing.SdkTotalMs);
            gpu.Add(result.Timing.InferenceMs);
        }

        totals.Sort();
        gpu.Sort();
        timings.Add(
            new
            {
                batch = count,
                batchP50Ms = totals[25],
                batchP95Ms = totals[47],
                amortizedP50Ms = totals[25] / count,
                imagesPerSecond = 1000 * count / totals[25],
                gpuP50Ms = gpu[25]
            });
    }
}

File.WriteAllText(
    Path.Combine(output, "report.json"),
    JsonSerializer.Serialize(
    new
    {
        passed = true,
        task = model.Contract.Task,
        profile = model.Batch,
        assertions,
        cases,
        timings
    },
    ModelContract.JsonOptions));
Console.WriteLine($"Batch {model.Contract.Task} passed: {assertions} checks; {model.Batch}");
