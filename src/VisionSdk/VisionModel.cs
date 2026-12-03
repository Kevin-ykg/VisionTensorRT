using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace VisionSdk;

/// <summary>五类 SDK 的共享边界：校验、生命周期、串行调用及托管复制。算法由 C++ 任务持有。</summary>
public abstract partial class VisionModel : IDisposable
{
    private readonly object gate = new();
    private readonly ModelHandle handle;

    public ModelContract Contract { get; }

    /// <summary>模型只在构造时初始化：读取契约、校验 engine 哈希、配置 DLL 搜索路径并创建对应原生任务。</summary>
    protected VisionModel(string manifest, RuntimeSettings runtime, string expectedTask)
    {
        // 1. 读取离线构建的模型契约，防止任务类型、文件或类别表与 engine 混用。
        Contract = ModelContract.Load(manifest);
        if (Contract.Task != expectedTask)
            throw new ArgumentException($"需要 {expectedTask} 模型，实际为 {Contract.Task}。");
        string engine = Path.GetFullPath(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(manifest))!, Contract.Engine));
        if (Contract.EngineSha256.Length != 64)
            throw new InvalidDataException("缺少 engine SHA256，请重新构建模型。");
        using (var file = File.OpenRead(engine))
        {
            if (!Convert.ToHexString(SHA256.HashData(file)).Equals(Contract.EngineSha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("engine 与说明文件的 SHA256 不匹配。");
        }

        // 2. SDK 只负责传递契约；真正的模型加载和张量验证在具体 C++ 任务 Initialize。
        Native.Configure(runtime);
        var config = new NativeConfig
        {
            Size = Marshal.SizeOf<NativeConfig>(),
            Version = 1,
            Task = Contract.Task switch
            {
                "detect" => 0,
                "classify" => 1,
                "segment" => 2,
                "pose" => 3,
                "obb" => 4,
                _ => throw new NotSupportedException()
            },
            Width = Contract.Width,
            Height = Contract.Height,
            Classes = Contract.Labels.Length,
            Layout = Contract.Layout switch
            {
                "BCN" => 0,
                "BNC" => 1,
                "BC" => 2,
                _ => throw new NotSupportedException("输出布局")
            },
            Keypoints = Contract.KeypointCount,
            KeypointDimensions = Contract.KeypointDimensions,
            MaskChannels = Contract.MaskChannels,
            MaxDetections = 1000,
            Device = 0
        };
        Native.Check(Native.Create(engine, runtime.TensorRtLibrary, config, out var pointer));
        handle = new ModelHandle(pointer);
        try
        {
            ValidateBatchContract();
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }

    /// <summary>按 JSON task 自动创建具体任务；业务已知类型时也可直接 new Detector 等。</summary>
    public static VisionModel Open(string manifest, RuntimeSettings runtime) => ModelContract.Load(manifest).Task switch
    {
        "detect" => new Detector(manifest, runtime),
        "classify" => new Classifier(manifest, runtime),
        "segment" => new Segmenter(manifest, runtime),
        "pose" => new PoseEstimator(manifest, runtime),
        "obb" => new ObbDetector(manifest, runtime),
        _ => throw new NotSupportedException("模型任务")
    };

    /// <summary>向对应 C++ 任务传入 BGR24，返回独立拥有数据的托管结果。</summary>
    public virtual Prediction Detect(IntPtr bgr, int width, int height, int stride, InferenceOptions? options = null) => Infer(bgr, width, height, stride, options);

    /// <summary>托管 BGR24 重载，校验容量并在本次同步调用期间固定数组；结果由 SDK 独立复制。</summary>
    public virtual Prediction Detect(byte[] bgr, int width, int height, int stride, InferenceOptions? options = null) => Infer(bgr, width, height, stride, options);

    // 保留第一版 Predict API，已有调用者无需迁移；新代码可统一使用 Detect。
    /// <summary>兼容旧版本的单图命名，委托给 Detect；指针和 stride 的约定完全相同。</summary>
    public Prediction Predict(IntPtr bgr, int width, int height, int stride, InferenceOptions? options = null) => Detect(bgr, width, height, stride, options);

    /// <summary>兼容旧版本的托管单图入口，不增加额外推理或像素副本。</summary>
    public Prediction Predict(byte[] bgr, int width, int height, int stride, InferenceOptions? options = null) => Detect(bgr, width, height, stride, options);

    /// <summary>仅做原生调用和结果复制；输入指针在返回前保持有效，算法位于各 C++ 任务。</summary>
    protected unsafe Prediction Infer(IntPtr bgr, int width, int height, int stride, InferenceOptions? options)
    {
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(handle.IsClosed, this);
            CheckBatchCount(1);
            var timer = Stopwatch.StartNew();
            options ??= new();
            var config = new NativeOptions
            {
                Confidence = options.Confidence,
                IoU = options.IoU,
                ClassAgnostic = options.ClassAgnostic ? 1 : 0,
                MaxDetections = options.MaxDetections
            };
            // F11 进入 vt_infer，再进入对应的 DetectionTask/ClassificationTask/...::Detect。
            Native.Check(Native.Infer(handle, bgr, width, height, stride, config, out var result));
            var objects = CopyObjects(result);
            // 必须在同实例锁内复制：下一次原生 Detect 会复用输出内存，托管副本独立持有。
            return new(
                objects,
                new(
                result.Preprocess,
                result.Inference,
                result.Postprocess,
                result.Total,
                timer.Elapsed.TotalMilliseconds));
        }
    }

    // 单图与批量共用同一份结构复制逻辑，避免 mask/keypoint 的所有权出现不同约定。
    /// <summary>复制借用的对象/关键点/掩膜缓冲区并解析类别标签；必须在同实例锁内、下次原生推理之前完成。</summary>
    private unsafe IReadOnlyList<VisionObject> CopyObjects(NativeResult result)
    {
        var objects = new List<VisionObject>(result.Count);
        var data = (NativeObject*)result.Objects;
        var points = (NativePoint*)result.Points;
        for (int i = 0; i < result.Count; i++)
        {
            var item = data[i];
            var keypoints = new Keypoint[item.PointCount];
            for (int j = 0; j < item.PointCount; j++)
            {
                var p = points[item.PointOffset + j];
                keypoints[j] = new(p.X, p.Y, p.Confidence);
            }

            InstanceMask? mask = null;
            if (item.MaskOffset >= 0 && item.MaskWidth > 0 && item.MaskHeight > 0)
            {
                var pixels = new byte[checked(item.MaskWidth * item.MaskHeight)];
                Marshal.Copy(result.Masks + item.MaskOffset, pixels, 0, pixels.Length);
                mask = new(item.MaskX, item.MaskY, item.MaskWidth, item.MaskHeight, pixels);
            }

            objects.Add(
                new(
                item.ClassId,
                Contract.Labels[item.ClassId],
                item.Confidence,
                item.Cx,
                item.Cy,
                item.Width,
                item.Height,
                item.Angle,
                keypoints,
                mask));
        }

        return objects;
    }

    /// <summary>固定数组地址并转入指针重载；fixed 结束即允许 GC 移动数组，原生层不能保留输入指针。</summary>
    protected unsafe Prediction Infer(byte[] bgr, int width, int height, int stride, InferenceOptions? options)
    {
        ArgumentNullException.ThrowIfNull(bgr);
        ValidateImageBuffer(width, height, stride, bgr.LongLength);
        fixed (byte* p = bgr)
            return Infer((IntPtr)p, width, height, stride, options);
    }

    /// <summary>导出上次 Detect 的 FP32 I/O，供离线数值比对。需先完成一次推理。</summary>
    public void DumpTensors(string directory)
    {
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(handle.IsClosed, this);
            Native.Check(Native.Dump(handle, Path.GetFullPath(directory)));
        }
    }

    /// <summary>与推理使用同一个 gate，确保释放句柄前没有在途调用；SafeHandle 负责最终 native 销毁。</summary>
    public void Dispose()
    {
        lock (gate)
            handle.Dispose();
        GC.SuppressFinalize(this);
    }
}
