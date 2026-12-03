using System.IO;
using System.Windows;
using System.Windows.Input;
using Microsoft.Win32;
using VisionSdk;

namespace VisionWpf;

/// <summary>结果缓存和“另存为”的界面编排；编码/JSON 与文件替换分别在独立类中实现。</summary>
public sealed partial class MainViewModel
{
    private ResultSession? resultSession;
    private bool enableResultSaving = true;
    private bool currentResultSavingEnabled = true;
    private bool hasProcessedInput;

    /// <summary>只影响下一次输入；处理中禁止切换，已完成的可保存结果不会因开关改变而丢弃。</summary>
    public bool EnableResultSaving
    {
        get => enableResultSaving;
        set
        {
            if (busy || enableResultSaving == value)
                return;
            enableResultSaving = value;
            Changed();
            Changed(nameof(ResultSavingHint));
            Changed(nameof(SaveDescription));
        }
    }

    public string ResultSavingHint => EnableResultSaving
        ? "开启：保留标注图片/视频和 JSON，完成后可保存。"
        : "关闭：仅推理与预览，不编码、不缓存。需要保存时请开启后重新处理。";

    // 只供完成后的回归核对；不从 UI 线程读取正在写入的 FrameCount。
    internal bool HasResultCache => resultSession is not null;

    internal long CachedFrameCount => resultSession?.FrameCount ?? 0;

    public ICommand SaveCommand { get; private set; } = null!;

    public bool CanSave => !busy && resultSession is { IsReady: true };

    /// <summary>优先显示已完成结果，再显示本次仅预览状态，最后才描述下一次输入的保存开关。</summary>
    public string SaveDescription
    {
        get
        {
            if (resultSession is { IsReady: true } result)
            {
                if (!result.IsVideo)
                    return "原图分辨率 PNG + 结果 JSON";
                string extent = result.Completion == "completed" ? "完整视频" : "已处理片段";
                return $"{extent} · {result.FrameCount} 帧\nMP4（无音轨）+ 逐帧 JSON";
            }

            if (hasProcessedInput && !currentResultSavingEnabled)
                return "本次仅预览，未保留可保存数据。请开启“保留结果用于保存”后重新处理。";
            return EnableResultSaving
                ? "处理完成后可保存。视频导出不含音轨。"
                : "仅预览模式：不生成图片/视频编码文件或结果 JSON。";
        }
    }

    /// <summary>释放上一输入拥有的临时文件并更新按钮；必须在在途处理/复制结束后调用。</summary>
    private void ClearResult()
    {
        resultSession?.Dispose();
        resultSession = null;
        hasProcessedInput = false;
        Changed(nameof(CanSave));
        Changed(nameof(SaveDescription));
    }

    /// <summary>按操作开始时冻结的开关创建会话；关闭时不创建目录、编码器或 JSON 文件。</summary>
    private void BeginResult(
        string path,
        bool video,
        VisionModel current,
        InferenceOptions options,
        bool retainResults,
        double fps = 0,
        ImageTileSummary? tiles = null)
    {
        currentResultSavingEnabled = retainResults;
        hasProcessedInput = true;
        // 旧会话已在 UI 线程清理；视频 Append 交由唯一后台消费者，Finish 必须等待消费者退出。
        resultSession = retainResults
            ? new ResultSession(Path.Combine(root, "artifacts", "result-cache"), path, video, current.Contract, options, fps, tiles)
            : null;
    }

    /// <summary>UI 线程选择文件并确认覆盖，后台成对导出；失败保留缓存供用户换位置或重试。</summary>
    private async Task SaveAsync()
    {
        var result = resultSession!;
        var dialog = new SaveFileDialog
        {
            Title = "保存标注结果（同时生成同名扩展名 + .json）",
            Filter = result.IsVideo ? "标注视频 MP4|*.mp4" : "标注图片 PNG|*.png",
            FileName = Path.GetFileNameWithoutExtension(result.SourcePath) + "_推理结果" + result.Extension,
            DefaultExt = result.Extension,
            AddExtension = true,
            OverwritePrompt = true
        };
        if (dialog.ShowDialog() != true)
            return;
        // 系统对话框只询问媒体文件；配套 JSON 存在时也必须显式确认覆盖。
        string sidecar = dialog.FileName + ".json";
        if (File.Exists(sidecar) &&
            MessageBox.Show(
                $"配套结果文件已存在：\n{sidecar}\n\n是否同时覆盖？",
                "覆盖结果 JSON",
                MessageBoxButton.YesNo,
                MessageBoxImage.Question) != MessageBoxResult.Yes)
            return;
        SetBusy(true);
        Status = "正在保存标注文件和 JSON…";
        await Task.Run(() => result.Export(dialog.FileName, overwrite: true));
        Status = $"已保存：{dialog.FileName}；JSON：{sidecar}";
    }

    /// <summary>无文件对话框的回归入口；与按钮共用同一缓存导出实现。</summary>
    /// <remarks>回归调用者需等待返回任务后再释放 ViewModel；本入口不弹出确认框，默认拒绝覆盖。</remarks>
    internal Task ExportResultAsync(string path, bool overwrite = false)
    {
        if (!CanSave)
            throw new InvalidOperationException("当前没有已完成、可保存的结果。");
        var result = resultSession!;
        return Task.Run(() => result.Export(path, overwrite));
    }
}
