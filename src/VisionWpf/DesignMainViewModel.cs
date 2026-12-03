using System.Windows;
using System.Windows.Input;

namespace VisionWpf;

/// <summary>只供 XAML 设计器排版；不访问文件、不加载 CUDA/TensorRT，计时及 FPS 均为示例。</summary>
public sealed class DesignMainViewModel
{
    public ModelChoice[] Models { get; } = [new(
        "yolo11n.b1-4-8.fp16",
        "models/batch/detect_fp16/yolo11n.b1-4-8.fp16.json",
        "动态 Batch 1–8 · 检测",
        true)];

    public string ModelCatalogText => "24 个模型 · 9 个动态 · 含子目录";

    /// <summary>选择固定示例模型供设计器展示；所有数据仅用于排版，不读取配置或初始化 native DLL。</summary>
    public DesignMainViewModel() => SelectedModel = Models[0];

    public ModelChoice SelectedModel { get; set; }

    public bool CanChange => true;

    public string ModelDescription => "YOLO11n\n检测 · 混合精度\n640 × 640 · 80 类";

    public string SourceName => "选择图片或视频";

    public double Confidence { get; set; } = .25;

    public double IoU { get; set; } = .45;

    public ICommand? LoadCommand => null;

    public ICommand? BrowseModelCommand => null;

    public ICommand? RefreshModelsCommand => null;

    public ICommand? ImageCommand => null;

    public ICommand? VideoCommand => null;

    public ICommand? StopCommand => null;

    public ICommand? SaveCommand => null;

    public bool EnableResultSaving { get; set; } = true;

    public bool EnableLowLatency { get; set; } = true;

    public string LowLatencyHint => "空闲时保持 GPU 热态，会增加功耗；处理图片或视频时暂停后台预热。";

    public string ResultSavingHint => "开启：保留标注图片/视频和 JSON，完成后可保存。";

    public bool CanSave => false;

    public string SaveDescription => "处理完成后可保存。视频导出不含音轨。";

    public DisplayFrame? Frame => null;

    public Visibility EmptyVisibility => Visibility.Visible;

    public string PreprocessText => "0.50 ms";

    public string InferenceText => "2.10 ms";

    public string PostprocessText => "0.70 ms";

    public string TotalText => "3.30 ms";

    public int[] BatchSizes { get; } = [1, 2, 3, 4];

    public int SelectedBatchSize { get; set; } = 4;

    public string BatchTimingText => "整批 4 张 · 有效 4 张 · SDK 均摊 0.83 ms/张";

    public string VideoFpsText => "视频 FPS：60.0";

    public string VideoProgressText => "设计示例 · 120 帧 · 平均 58.6 FPS";

    public string ResultTitle => "推理结果 · 设计时示例";

    public string ResultText => "person  92.0%\nbus  88.0%";

    public string Status => "设计时预览数据，不加载模型或 GPU。";
}
