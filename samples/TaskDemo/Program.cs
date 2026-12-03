using OpenCvSharp;
using VisionSdk;

try
{
    // 不依赖 WPF 的最小调用示例。设为启动项目即可 F5，默认执行检测。
    // 可选参数：TaskDemo <detect|classify|segment|pose|obb> <模型.json> <图片路径>
    var directory = new DirectoryInfo(AppContext.BaseDirectory);
    while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "local.settings.json")))
        directory = directory.Parent;
    string root = directory?.FullName ?? throw new DirectoryNotFoundException("找不到 VisionTensorRT 根目录。");
    string taskType = args.Length > 0 ? args[0] : "detect";
    string manifest = args.Length > 1 ? Path.GetFullPath(args[1]) : Path.Combine(root, "models", "yolo11n.fp16.json");
    string imagePath = args.Length > 2
        ? Path.GetFullPath(args[2])
        : Path.GetFullPath(Path.Combine(root, "../UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片/bus.jpg"));
    // 1. 读取本机 CUDA / TensorRT 运行库配置。
    var runtime = RuntimeSettings.Load(Path.Combine(root, "local.settings.json"));
    // 2. 初始化所需任务。固定做检测时，直接写：using var detector = new Detector(manifest, runtime);
    using VisionModel task = taskType switch
    {
        "detect" => new Detector(manifest, runtime),
        "classify" => new Classifier(manifest, runtime),
        "segment" => new Segmenter(manifest, runtime),
        "pose" => new PoseEstimator(manifest, runtime),
        "obb" => new ObbDetector(manifest, runtime),
        _ => throw new ArgumentException("未知任务类型。")
    };
    // 3. 图像解码放在调用方；SDK 接收 BGR24，不依赖 OpenCV 或 WPF。
    using var image = Cv2.ImDecode(File.ReadAllBytes(imagePath), ImreadModes.Color);
    if (image.Empty())
        throw new InvalidDataException("无法读取图片。");
    var options = new InferenceOptions(Confidence: 0.25f, IoU: 0.45f, MaxDetections: taskType == "classify" ? 5 : 100);
    // 4. F11：C# Detect → vt_infer → 对应 C++ 任务的 Detect / Preprocess / Postprocess。
    Prediction result = task.Detect(image.Data, image.Width, image.Height, checked((int)image.Step()), options);
    // 5. 在这里打断点即可检查完整结果；无需从 UI 或绘制代码反推结果。
    IReadOnlyList<VisionObject> objects = result.Objects;
    foreach (var item in objects)
    {
        Console.WriteLine($"{item.ClassId}: {item.Label}, confidence={item.Confidence:F4}");
        if (taskType != "classify")
            Console.WriteLine(
                $"  center=({item.CenterX:F1}, {item.CenterY:F1}), size=({item.Width:F1}, {item.Height:F1}), angle={item.Angle:F4} rad");
        if (item.Mask is { } mask)
            Console.WriteLine(
                $"  mask ROI: x={mask.X}, y={mask.Y}, width={mask.Width}, height={mask.Height}, bytes={mask.Pixels.Length}");
        foreach (var point in item.Keypoints)
            Console.WriteLine($"  keypoint: ({point.X:F1}, {point.Y:F1}), confidence={point.Confidence:F4}");
    }

    Console.WriteLine($"Objects={objects.Count}; SDK={result.Timing.SdkTotalMs:F3} ms (single call; not a benchmark)");
    // 6. 原生任务绘制；调用方只负责编码和保存。
    var annotated = task.GenerateImage(image.Data, image.Width, image.Height, checked((int)image.Step()), result);
    using var output = new Mat(annotated.Height, annotated.Width, MatType.CV_8UC3, annotated.Pixels, annotated.Stride);
    Cv2.ImEncode(".png", output, out var png);
    string outputPath = Path.Combine(root, "artifacts", $"task-demo-{taskType}.png");
    Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
    File.WriteAllBytes(outputPath, png);
    Console.WriteLine($"GenerateImage output: {outputPath}");
    // using 负责释放模型、TensorRT context 和显存。视频场景在循环外创建任务，逐帧调用 Detect。
    return 0;
}
catch (Exception error)
{
    Console.Error.WriteLine(error.Message);
    return 1;
}
