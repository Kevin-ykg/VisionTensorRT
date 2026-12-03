using System.IO;
using System.Text.Json;
using VisionSdk;

namespace VisionWpf;

/// <summary>列表显示的模型信息。只读取部署契约；列举文件不会初始化 GPU。</summary>
public sealed record ModelChoice(string Name, string Path, string Summary = "", bool IsDynamic = false);

public sealed record ModelScanResult(IReadOnlyList<ModelChoice> Models, int SkippedFiles);

/// <summary>
/// models 下可以按任务、训练实验或 batch 分子目录。只列出可部署的 JSON + engine，
/// 跳过导出预览、损坏 JSON 和缺失 engine；真正加载时仍由 SDK 校验哈希及实际 profile。
/// </summary>
public static class ModelCatalog
{
    /// <summary>读取单个部署 JSON 并确认配套 engine 存在；此处不计算哈希、不分配 GPU 资源。</summary>
    public static ModelChoice ReadChoice(string path)
    {
        path = System.IO.Path.GetFullPath(path);
        var contract = ModelContract.Load(path);
        var engine = System.IO.Path.GetFullPath(contract.Engine, System.IO.Path.GetDirectoryName(path)!);
        if (!File.Exists(engine))
            throw new FileNotFoundException("模型对应的 engine 不存在。", engine);
        string task = contract.Task switch
        {
            "detect" => "检测",
            "classify" => "分类",
            "segment" => "分割",
            "pose" => "关键点",
            "obb" => "旋转框",
            _ => contract.Task
        };
        string batch = contract.Batch.Dynamic
            ? $"动态 Batch {contract.Batch.Min}–{contract.Batch.Max}"
            : $"固定 Batch {contract.Batch.Max}";
        return new(
            System.IO.Path.GetFileNameWithoutExtension(path),
            path,
            $"{batch} · {task}",
            contract.Batch.Dynamic);
    }

    /// <summary>递归扫描并跳过无效项，以动态模型优先排序；单个目录不可访问不会中断整份列表。</summary>
    public static ModelScanResult Scan(string folder)
    {
        var choices = new List<ModelChoice>();
        int skipped = 0;
        if (!Directory.Exists(folder))
            return new(choices, skipped);
        var options = new EnumerationOptions
        {
            RecurseSubdirectories = true,
            IgnoreInaccessible = true,
            // 不跟随目录链接，避免循环或把项目之外的模型目录带进来。
            AttributesToSkip = FileAttributes.ReparsePoint | FileAttributes.Hidden | FileAttributes.System
        };
        foreach (string path in Directory.EnumerateFiles(folder, "*.json", options))
        {
            // metadata/ 是导出工具的检查预览目录，不能作为部署模型。
            if (System.IO.Path.GetRelativePath(folder, path)
                .Split(System.IO.Path.DirectorySeparatorChar)
                .Any(part => part.Equals("metadata", StringComparison.OrdinalIgnoreCase)))
            {
                skipped++;
                continue;
            }

            try
            {
                choices.Add(ReadChoice(path));
            }
            catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException or JsonException or ArgumentException or NotSupportedException)
            {
                // 单个实验目录的无效文件不能阻止其他模型出现在列表里。
                skipped++;
            }
        }

        return new(
            choices.OrderByDescending(item => item.IsDynamic)
                .ThenBy(item => item.Name, StringComparer.OrdinalIgnoreCase)
                .ThenBy(item => item.Path, StringComparer.OrdinalIgnoreCase)
                .ToArray(),
            skipped);
    }
}
