using System.IO;
using VisionSdk;

namespace VisionWpf;

/// <summary>模型目录、任务工厂和加载切换；新实例初始化成功后才替换当前模型。</summary>
public sealed partial class MainViewModel
{
    /// <summary>重新扫描模型目录并保留仍有效的选择；仅检查部署文件，不触发 engine 反序列化或显存分配。</summary>
    private void RefreshModels()
    {
        string? previous = SelectedModel?.Path;
        string folder = Path.Combine(root, "models");
        var scan = ModelCatalog.Scan(folder);
        Models.Clear();
        foreach (var choice in scan.Models)
            Models.Add(choice);
        string preferred = Path.Combine(folder, "batch", "detect_fp16", "yolo11n.b1-4-8.fp16.json");
        // 选择优先级：仍存在的用户选择 → 默认动态检测模型 → 任一动态模型 → 首项。
        SelectedModel = Models.FirstOrDefault(x => string.Equals(x.Path, previous, StringComparison.OrdinalIgnoreCase))
            ?? Models.FirstOrDefault(x => string.Equals(x.Path, preferred, StringComparison.OrdinalIgnoreCase))
            ?? Models.FirstOrDefault(x => x.IsDynamic)
            ?? Models.FirstOrDefault();
        UpdateCatalogText(scan.SkippedFiles);
    }

    /// <summary>将文件对话框或回归入口提供的路径规范化、去重并选中；实际加载由 LoadAsync 执行。</summary>
    private void SelectModel(string path)
    {
        string fullPath = Path.GetFullPath(path);
        var choice = Models.FirstOrDefault(x => string.Equals(x.Path, fullPath, StringComparison.OrdinalIgnoreCase));
        if (choice is null)
        {
            choice = ModelCatalog.ReadChoice(fullPath);
            Models.Add(choice);
            UpdateCatalogText();
        }

        SelectedModel = choice;
    }

    /// <summary>刷新模型数量、动态模型数及跳过文件数，通知 XAML 更新目录摘要。</summary>
    private void UpdateCatalogText(int skipped = 0)
    {
        ModelCatalogText = $"{Models.Count} 个模型 · {Models.Count(x => x.IsDynamic)} 个动态 · 含子目录" + (skipped > 0
            ? $"；跳过 {skipped} 个不可部署文件"
            : "");
        Changed(nameof(ModelCatalogText));
    }

    // 后台创建并预热新实例，成功后才替换旧模型；失败时旧模型仍可使用。
    /// <summary>
    /// 后台创建并预热；低延迟模式优先准备单图的 Min batch，并维持空闲热态。
    /// 成功后替换旧模型、清空旧显示/缓存，并以真实 profile 更新批量选择。
    /// </summary>
    private async Task LoadAsync()
    {
        if (SelectedModel is null)
            return;
        SetBusy(true);
        Status = "正在加载模型并预热…";
        if (idleWarmup is not null)
            await idleWarmup.WaitForIdleAsync();
        var manifest = SelectedModel.Path;
        var runtime = RuntimeSettings.Load(Path.Combine(root, "local.settings.json"));
        bool lowLatency = EnableLowLatency;
        var next = await Task.Run(() =>
        {
            // 在对应 SDK 构造函数及 C++ 任务 Initialize 上设置模型加载断点。
            var instance = CreateTask(manifest, runtime);
            try
            {
                WarmupLoadedModel(instance, lowLatency);
                return instance;
            }
            catch
            {
                instance.Dispose();
                throw;
            }
        });
        if (idleWarmup is not null)
            await idleWarmup.DisposeAsync();
        model?.Dispose();
        model = next;
        SetTileDefaults(next.Contract);
        InstallIdleWarmup(next);
        ClearResult();
        BatchSizes.Clear();
        for (int count = next.Batch.Min; count <= next.Batch.Max; ++count)
            BatchSizes.Add(count);
        SelectedBatchSize = next.Batch.Opt;
        Frame = null;
        ResetVideoStatistics();
        ModelDescription = $"{next.Contract.Name}\n{next.Contract.Task} · {next.Contract.Precision.ToUpperInvariant()}\n{next.Contract.Width} × {next.Contract.Height} · {next.Contract.Labels.Length} 类\nBatch {next.Batch.Min}–{next.Batch.Max} · 优化值 {next.Batch.Opt}";
        Status = "模型已就绪。SDK 耗时不包含解码、标注图生成和界面呈现。";
    }

    // JSON 的 task 决定具体 SDK 类型；构造函数会再次校验 engine 与模型契约。
    /// <summary>读取 task 后选择五类 SDK 构造函数；这是界面进入各 C++ Initialize 的模型工厂入口。</summary>
    private static VisionModel CreateTask(string manifest, RuntimeSettings runtime)
    {
        var contract = ModelContract.Load(manifest);
        return contract.Task switch
        {
            "detect" => new Detector(manifest, runtime),
            "classify" => new Classifier(manifest, runtime),
            "segment" => new Segmenter(manifest, runtime),
            "pose" => new PoseEstimator(manifest, runtime),
            "obb" => new ObbDetector(manifest, runtime),
            _ => throw new NotSupportedException($"不支持的模型任务：{contract.Task}")
        };
    }
}
