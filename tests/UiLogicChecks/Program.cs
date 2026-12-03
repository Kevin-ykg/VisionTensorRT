using System.Text.Json;
using System.Text.Json.Nodes;
using VisionSdk;
using VisionWpf;

// 验证时间与外部 JSON 边界，不依赖算法 DLL/GPU。可直接 dotnet run --project 此目录。
string root = args.Length == 1 ? Path.GetFullPath(args[0]) : Environment.CurrentDirectory;
string output = Environment.GetEnvironmentVariable("VISION_TEST_OUTPUT") ?? Path.Combine(root, "artifacts", "onboarding-20261013");
Directory.CreateDirectory(output);
int checks = 0;
ImageTileChecks.Run(Check);

// 累计通过的边界断言；失败携带具体场景说明。
void Check(bool condition, string message)
{
    if (!condition)
        throw new InvalidOperationException(message);
    checks++;
}

// 检查非法配置抛出预期异常，确保 UI/SDK 边界明确拒绝错误输入。
void Reject<T>(Action action)
    where T : Exception
{
    try
    {
        action();
    }
    catch (T)
    {
        checks++;
        return;
    }

    throw new InvalidOperationException($"Expected {typeof(T).Name}");
}

// 下列时间单位是秒，显式注入时间避免依赖真实睡眠；随后再验证非法契约与文件边界。
var meter = new VideoFrameRateMeter();
Check(meter.Frames == 0 && meter.FramesPerSecond == 0, "新视频应清空统计");
for (int i = 1; i <= 10; i++)
    meter.CompleteFrame(i * 0.05);
Check(meter.Frames == 10 && Math.Abs(meter.FramesPerSecond - 20) < 1e-9, "半秒十帧应为 20 FPS");
for (int i = 1; i <= 5; i++)
    meter.CompleteFrame(0.5 + i * 0.1);
Check(Math.Abs(meter.FramesPerSecond - 10) < 1e-9, "较慢第二窗口应为 10 FPS");
Check(Math.Abs(meter.AverageFramesPerSecond - 15) < 1e-9, "平均值应按全段总帧数/总时间计算");
meter.Finish();
Check(meter.FramesPerSecond == 10, "结束应保留最后完整窗口");
var shortVideo = new VideoFrameRateMeter();
shortVideo.CompleteFrame(0.04);
shortVideo.Finish();
Check(shortVideo.FramesPerSecond == 25, "不足半秒的单帧视频应有可用 FPS");
var empty = new VideoFrameRateMeter();
empty.Finish();
Check(empty.FramesPerSecond == 0 && empty.AverageFramesPerSecond == 0, "空视频不可除零");
Reject<ArgumentOutOfRangeException>(() => meter.CompleteFrame(0.9));
Reject<ArgumentOutOfRangeException>(() => meter.CompleteFrame(double.NaN));
Reject<ArgumentOutOfRangeException>(() => meter.CompleteFrame(double.PositiveInfinity));
var original = JsonNode.Parse(File.ReadAllText(Path.Combine(root, "models", "yolo11n.fp32.json")))!.AsObject();
string temporary = Path.Combine(output, "invalid-contract.json");
foreach (var mutate in new Action<JsonObject>[]
{
    x => x["labels"] = null,
    x => x["skeleton"] = null,
    x => x["skeleton"] = new JsonArray((JsonNode? )null),
    x => x["width"] = 0,
    x => x["height"] = 8193,
    x => x["task"] = "unknown",
    x => x["layout"] = "BC",
    x => x["engineSha256"] = null,
    x => x["engineSha256"] = new string ('z', 64),
    x => x["engine"] = "",
    x => x["embeddedNms"] = true,
    x => x["batch"] = null,
    x =>
    {
        x["schemaVersion"] = 2;
        x["batch"] = new JsonObject
        {
            ["min"] = 0,
            ["opt"] = 4,
            ["max"] = 8,
            ["dynamic"] = true
        };
    },
    x =>
    {
        x["schemaVersion"] = 2;
        x["batch"] = new JsonObject
        {
            ["min"] = 1,
            ["opt"] = 9,
            ["max"] = 8,
            ["dynamic"] = true
        };
    },
    x =>
    {
        x["schemaVersion"] = 2;
        x["batch"] = new JsonObject
        {
            ["min"] = 1,
            ["opt"] = 4,
            ["max"] = 65,
            ["dynamic"] = true
        };
    },
    x =>
    {
        x["schemaVersion"] = 2;
        x["batch"] = new JsonObject
        {
            ["min"] = 1,
            ["opt"] = 4,
            ["max"] = 8,
            ["dynamic"] = false
        };
    },
    x => x["batch"] = new JsonObject
    {
        ["min"] = 4,
        ["opt"] = 4,
        ["max"] = 4,
        ["dynamic"] = false
    },
    x =>
    {
        x["task"] = "pose";
        x["keypointCount"] = 17;
        x["keypointDimensions"] = 4;
    },
    x =>
    {
        x["task"] = "segment";
        x["maskChannels"] = 0;
    },
    x =>
    {
        x["task"] = "classify";
        x["layout"] = "BC";
        x["width"] = 224;
        x["height"] = 225;
    },
})
{
    var invalid = original.DeepClone().AsObject();
    mutate(invalid);
    File.WriteAllText(temporary, invalid.ToJsonString());
    Reject<InvalidDataException>(() => ModelContract.Load(temporary));
}

int models = 0;
foreach (string path in Directory.GetFiles(Path.Combine(root, "models"), "*.json"))
{
    Check(ModelContract.Load(path).Labels.Length > 0, path);
    models++;
}

// 真实目录包含多个子目录动态模型；不得退回只扫描顶层的旧行为。
var catalog = ModelCatalog.Scan(Path.Combine(root, "models"));
Check(catalog.Models.Any(x => x.Name == "yolo11n.b1-4-8.fp16" && x.IsDynamic), "未发现子目录中的动态检测模型");
foreach (string task in new[]
{
    "detect",
    "classify",
    "segment",
    "pose",
    "obb"
})
    Check(catalog.Models.Any(x => x.IsDynamic && ModelContract.Load(x.Path).Task == task), $"动态 {task} 缺失");
Check(catalog.Models.First().IsDynamic, "动态模型应优先显示");
// 隔离测试：一个缺失/损坏/预览 JSON 不能中断递归扫描，也不应进入模型下拉列表。
string scanFolder = Path.Combine(root, "artifacts", "model-catalog-20261013", "fixtures");
Directory.CreateDirectory(scanFolder);
Directory.CreateDirectory(Path.Combine(scanFolder, "nested"));
Directory.CreateDirectory(Path.Combine(scanFolder, "metadata"));
File.WriteAllBytes(Path.Combine(scanFolder, "sample.engine"), [0]);
var fixture = original.DeepClone().AsObject();
fixture["engine"] = "sample.engine";
File.WriteAllText(Path.Combine(scanFolder, "fixed.json"), fixture.ToJsonString());
fixture["schemaVersion"] = 2;
fixture["batch"] = new JsonObject
{
    ["min"] = 1,
    ["opt"] = 4,
    ["max"] = 8,
    ["dynamic"] = true
};
fixture["engine"] = "../sample.engine";
File.WriteAllText(Path.Combine(scanFolder, "nested", "dynamic.json"), fixture.ToJsonString());
File.WriteAllText(Path.Combine(scanFolder, "metadata", "preview.json"), fixture.ToJsonString());
fixture["engine"] = "missing.engine";
File.WriteAllText(Path.Combine(scanFolder, "missing.json"), fixture.ToJsonString());
File.WriteAllText(Path.Combine(scanFolder, "invalid.json"), "{broken");
File.WriteAllText(Path.Combine(scanFolder, "invalid-contract.json"), "{}");
var isolated = ModelCatalog.Scan(scanFolder);
Check(isolated.Models.Count == 2 && isolated.SkippedFiles == 4, "不可部署文件过滤失败");
Check(isolated.Models[0].Summary == "动态 Batch 1–8 · 检测", "范围标签不正确");
File.WriteAllText(
    Path.Combine(root, "artifacts", "model-catalog-20261013", "catalog-checks.json"),
    JsonSerializer.Serialize(
    new
    {
        passed = true,
        count = catalog.Models.Count,
        dynamicCount = catalog.Models.Count(x => x.IsDynamic),
        catalog.Models
    },
    ModelContract.JsonOptions));
File.WriteAllText(
    Path.Combine(output, "ui-logic-checks.json"),
    JsonSerializer.Serialize(new
    {
        passed = true,
        checks,
        validModels = models
    }));
Console.WriteLine($"FPS/JSON boundary checks passed: {checks}, valid models: {models}");
ResultChecks.Run(root);

// 真实并发队列：验证背压、取消、排空、错误唤醒以及含收尾的 FPS，不需要 GPU。
await ResultFrameWriterChecks.RunAsync(root);

await IdleInferenceWarmupChecks.RunAsync();
