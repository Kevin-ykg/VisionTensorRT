using OpenCvSharp;
using VisionSdk;

// BatchDemo <模型.json> <图1> <图2> ...：所有图片组成一批，五类任务通用。
// 设置为启动项目，并在调试参数中指定文件；不要把固定 batch=1 的旧模型用于多图。
var images = new List<Mat>();
try
{
    var directory = new DirectoryInfo(AppContext.BaseDirectory);
    while (directory != null && !File.Exists(Path.Combine(directory.FullName, "local.settings.json")))
        directory = directory.Parent;
    string root = directory?.FullName ?? throw new DirectoryNotFoundException("找不到项目根目录。");
    // 无参数 F5 使用已验证的动态检测模型和两张本地素材；正式接入时替换为自己的路径。
    if (args.Length == 0)
        args = [Path.Combine(root, "models/batch/detect/yolo11n.b1-4-4.fp32.json"), Path.GetFullPath(Path.Combine(root, "../UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片/bus.jpg")), Path.GetFullPath(Path.Combine(root, "../UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片/1.bmp"))];
    if (args.Length < 2)
        throw new ArgumentException("用法：BatchDemo <模型.json> <图1> <图2> ...");
    var runtime = RuntimeSettings.Load(Path.Combine(root, "local.settings.json"));
    // 1. 只初始化一次。固定任务也可以直接 new Detector / Segmenter / Classifier 等。
    using var model = VisionModel.Open(Path.GetFullPath(args[0]), runtime);
    Console.WriteLine($"{model.Contract.Task}：batch {model.Batch.Min}..{model.Batch.Max}，优化值 {model.Batch.Opt}");
    int count = args.Length - 1;
    if (count < model.Batch.Min || count > model.Batch.Max)
        throw new ArgumentException($"本次有 {count} 张图片，超出该 engine 支持范围。");
    // 2. 输入可以具有不同原始宽高；每张图单独保存 stride 和 Letterbox/裁剪参数。
    foreach (string path in args.Skip(1))
    {
        var image = Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
        images.Add(image);
        if (image.Empty())
            throw new InvalidDataException($"无法读取图片：{path}");
    }

    var views = images.Select(image => new BgrImageView(image.Data, image.Width, image.Height, checked((int)image.Step())))
        .ToArray();
    // 3. 在 DetectBatch 中按 F11：vt_infer_batch → 具体任务 → Preprocess → 一次 enqueueV3 → Postprocess。
    // Mat 必须活到同步调用返回。SDK 会复制输出，结果不依赖下一次推理或输入的生命周期。
    BatchPrediction batch = model.DetectBatch(views, new(MaxDetections: model.Contract.Task == "classify" ? 5 : 100));
    Console.WriteLine(
        $"{count} 张 / {batch.EnqueueCount} 次执行：整批 {batch.Timing.SdkTotalMs:F2} ms，均摊 {batch.AmortizedMs:F2} ms/张");
    // 4. Results[i] 对应 views[i]，逐项读取、绘制、保存。单次输出耗时不是稳定性能基准。
    string outputDirectory = Path.Combine(root, "artifacts", "batch-demo");
    Directory.CreateDirectory(outputDirectory);
    for (int i = 0; i < count; ++i)
    {
        Prediction prediction = batch.Results[i];
        Console.WriteLine($"图片 {i}：{prediction.Objects.Count} 项");
        foreach (var item in prediction.Objects)
            Console.WriteLine($"  {item.Label}: {item.Confidence:F3}");
        var view = views[i];
        var annotated = model.GenerateImage(view.Pixels, view.Width, view.Height, view.Stride, prediction);
        using var result = new Mat(annotated.Height, annotated.Width, MatType.CV_8UC3, annotated.Pixels, annotated.Stride);
        Cv2.ImEncode(".png", result, out var png);
        File.WriteAllBytes(Path.Combine(outputDirectory, $"{i:D3}.png"), png);
    }

    Console.WriteLine($"结果目录：{outputDirectory}");
    return 0;
}
catch (Exception error)
{
    Console.Error.WriteLine(error.Message);
    return 1;
}
finally
{
    foreach (var image in images)
        image.Dispose();
}
