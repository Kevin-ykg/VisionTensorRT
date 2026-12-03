using System.Collections.ObjectModel;
using System.ComponentModel;
using System.IO;
using System.Runtime.CompilerServices;
using System.Windows.Input;
using Microsoft.Win32;
using VisionSdk;

namespace VisionWpf;

/// <summary>
/// 界面编排层：管理模型生命周期、文件解码、后台顺序处理与 UI 状态。
/// 算法和标注绘制分别进入 SDK 的 Detect / GenerateImage，不在 ViewModel 内重复实现。
/// </summary>
public sealed partial class MainViewModel : INotifyPropertyChanged
{
    private readonly string root;
    private VisionModel? model;
    private CancellationTokenSource? cancellation;
    private Task? activeTask;
    private bool busy;
    private DisplayFrame? frame;
    private string status = "选择模型后加载，然后打开测试素材。";
    private string modelDescription = "尚未加载模型";
    private string sourceName = "未选择输入";
    private ModelChoice? selected;
    // 阈值为 [0,1] 概率/交并比；每次输入开始时快照，后台不读取实时滑块值。
    private double confidence = .25;
    private double iou = .45;
    private string videoFpsText = "视频 FPS：—";
    private string videoProgressText = "含解码、推理、绘图、缓存收尾和 UI 交付";

    public ObservableCollection<int> BatchSizes { get; } = [1];

    private int selectedBatchSize = 1;

    public int SelectedBatchSize
    {
        get => selectedBatchSize;
        set
        {
            if (!BatchSizes.Contains(value))
                return;
            selectedBatchSize = value;
            Changed();
        }
    }

    internal int VideoBatches { get; private set; }

    internal int LastBatchSize { get; private set; }

    public string VideoFpsText
    {
        get => videoFpsText;
        private set
        {
            videoFpsText = value;
            Changed();
        }
    }

    public string VideoProgressText
    {
        get => videoProgressText;
        private set
        {
            videoProgressText = value;
            Changed();
        }
    }

    // 保留原始数值供运行验证读取；字符串只负责界面格式化。
    internal long VideoFrames { get; private set; }

    internal double VideoAverageFps { get; private set; }

    public ObservableCollection<ModelChoice> Models { get; } = [];

    public string ModelCatalogText { get; private set; } = "";

    public ModelChoice? SelectedModel
    {
        get => selected;
        set
        {
            selected = value;
            Changed();
        }
    }

    public bool CanChange => !busy;

    public string Status
    {
        get => status;
        private set
        {
            status = value;
            Changed();
        }
    }

    public string ModelDescription
    {
        get => modelDescription;
        private set
        {
            modelDescription = value;
            Changed();
        }
    }

    public string SourceName
    {
        get => sourceName;
        private set
        {
            sourceName = value;
            Changed();
        }
    }

    public double Confidence
    {
        get => confidence;
        set
        {
            confidence = value;
            Changed();
        }
    }

    public double IoU
    {
        get => iou;
        set
        {
            iou = value;
            Changed();
        }
    }

    public ICommand LoadCommand { get; }

    public ICommand BrowseModelCommand { get; }

    public ICommand RefreshModelsCommand { get; }

    public ICommand ImageCommand { get; }

    public ICommand VideoCommand { get; }

    public ICommand StopCommand { get; }

    /// <summary>在 UI 线程发现模型并绑定命令；构造阶段不初始化 GPU，加载/输入/保存均由命令统一管理异常。</summary>
    public MainViewModel()
    {
        root = FindRoot();
        var folder = Path.Combine(root, "models");
        RefreshModels();
        RefreshModelsCommand = new UiCommand(() =>
        {
            RefreshModels();
            Status = "模型列表已刷新；选择模型后点击加载。";
            return Task.CompletedTask;
        }, () => CanChange);
        LoadCommand = new UiCommand(() => GuardAsync(LoadAsync), () => CanChange && SelectedModel != null);
        BrowseModelCommand = new UiCommand(() => GuardAsync(async () =>
        {
            var d = new OpenFileDialog
            {
                Filter = "模型说明文件|*.json",
                InitialDirectory = folder
            };
            if (d.ShowDialog() != true)
                return;
            SelectModel(d.FileName);
            await LoadAsync();
        }), () => CanChange);
        ImageCommand = new UiCommand(() => GuardAsync(() => OpenMediaAsync(false)), () => CanChange && model != null);
        RetryImageCommand = new UiCommand(() => GuardAsync(() => StartMediaAsync(currentImagePath!, false)),
            () => CanChange && model is not null && currentImagePath is not null);
        VideoCommand = new UiCommand(() => GuardAsync(() => OpenMediaAsync(true)), () => CanChange && model != null);
        SaveCommand = new UiCommand(() => GuardAsync(SaveAsync), () => CanSave);
        StopCommand = new UiCommand(() =>
        {
            cancellation?.Cancel();
            Status = "正在停止…";
            return Task.CompletedTask;
        }, () => busy && cancellation != null);
    }

    /// <summary>从程序目录和当前目录向上查找 local.settings.json，兼容 VS、命令行与启动脚本。</summary>
    private static string FindRoot()
    {
        // 查找优先级：程序目录及其父目录，其次当前工作目录及其父目录。
        foreach (string start in new[] { AppContext.BaseDirectory, Environment.CurrentDirectory })
        {
            for (var directory = new DirectoryInfo(start); directory != null; directory = directory.Parent)
            {
                if (File.Exists(Path.Combine(directory.FullName, "local.settings.json")))
                    return directory.FullName;
            }
        }

        return Environment.CurrentDirectory;
    }

    /// <summary>在 UI 线程统一更新输入/保存按钮状态；通过命令重查询防止并发操作同一个模型或缓存。</summary>
    private void SetBusy(bool value)
    {
        busy = value || shuttingDown;
        if (busy)
            idleWarmup?.Pause();
        else
            idleWarmup?.Resume();
        Changed(nameof(CanChange));
        Changed(nameof(CanConfigureImageTiles));
        Changed(nameof(CanEditImageTileSizes));
        Changed(nameof(CanSave));
        Changed(nameof(SaveDescription));
        CommandManager.InvalidateRequerySuggested();
    }

    // 所有用户命令的统一异常出口；finally 恢复按钮并释放每次操作的取消源。
    /// <summary>保存当前异步任务供退出时等待；集中处理错误、取消和按钮恢复，避免资源在后台仍使用时被释放。</summary>
    private async Task GuardAsync(Func<Task> work)
    {
        try
        {
            activeTask = work();
            await activeTask;
        }
        catch (OperationCanceledException)
        {
            Status = "已停止。";
        }
        catch (Exception ex)
        {
            Status = "操作失败：" + ex.Message;
        }
        finally
        {
            SetBusy(false);
            cancellation?.Dispose();
            cancellation = null;
            activeTask = null;
        }
    }

    /// <summary>选择本地素材，冻结阈值和 batch，再在后台解码/推理；选择取消时保持当前结果。</summary>
    private async Task OpenMediaAsync(bool video)
    {
        var d = new OpenFileDialog
        {
            Filter = video ? "视频|*.mp4;*.avi;*.mkv;*.mov" : "图片|*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff",
            InitialDirectory = Path.GetFullPath(Path.Combine(root, "../UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"))
        };
        if (d.ShowDialog() != true)
            return;
        await StartMediaAsync(d.FileName, video);
    }

    private async Task StartMediaAsync(string path, bool video)
    {
        if (!video)
            currentImagePath = path;
        cancellation = new();
        await ProcessMediaFileAsync(path, video, cancellation.Token);
    }

    /// <summary>先取消并等待在途操作，再释放模型；不能在推理仍使用显存时 Dispose。</summary>
    /// <remarks>等待 activeTask 的目的包括推理和另存为复制；清理顺序是停止工作、释放模型、删除本次临时结果。</remarks>
    public async Task ShutdownAsync()
    {
        shuttingDown = true;
        SetBusy(true);
        cancellation?.Cancel();
        if (activeTask != null)
            try
            {
                await activeTask;
            }
            catch (Exception)
            {
                // 操作异常由 GuardAsync 显示；退出路径仍须继续释放模型和 CUDA 资源。
            }

        if (idleWarmup is not null)
        {
            await idleWarmup.DisposeAsync();
            idleWarmup = null;
        }
        model?.Dispose();
        model = null;
        ClearResult();
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    /// <summary>按属性名触发绑定更新；默认使用调用成员名，派生显示属性由调用方显式通知。</summary>
    private void Changed([CallerMemberName] string? name = null) => PropertyChanged?.Invoke(this, new(name));
}
