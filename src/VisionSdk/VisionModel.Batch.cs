using System.Diagnostics;
using System.Runtime.InteropServices;

namespace VisionSdk;

public abstract partial class VisionModel
{
    /// <summary>engine 实际支持的范围，初始化时已与 JSON 核对；不是临时修改 engine 的配置。</summary>
    public BatchProfile Batch { get; private set; } = new();

    /// <summary>
    /// 先检查扩展 ABI 对齐，再从 engine 读取真实 profile，与 JSON 逐项比对以避免手改元数据扩大范围。
    /// </summary>
    private void ValidateBatchContract()
    {
        if (Marshal.SizeOf<NativeBatchInfo>() != 24 ||
            Marshal.SizeOf<NativeImage>() != 24 ||
            Marshal.SizeOf<NativeBatchResult>() != 48)
            throw new InvalidOperationException("批量托管/原生结构对齐不一致。");
        var info = new NativeBatchInfo
        {
            Size = 24,
            Version = 1
        };
        Native.Check(Native.GetBatchInfo(handle, ref info));
        Batch = new(info.Min, info.Opt, info.Max, info.Dynamic != 0);
        if (Batch != Contract.Batch)
            throw new InvalidDataException("JSON batch 范围与 engine 的实际 profile 不匹配，请使用同次构建的文件。");
    }

    /// <summary>
    /// 一次 TensorRT 执行处理多张图，可混合原图分辨率。没有隐式凑批或补图；
    /// 固定 engine 必须传入精确数量，动态 engine 必须落在 Min..Max 内。
    /// </summary>
    /// <remarks>这是共享入口，不调用派生类的单图 Detect；具体算法由创建句柄时选定的 C++ 虚函数分派。</remarks>
    public unsafe BatchPrediction DetectBatch(IReadOnlyList<BgrImageView> images, InferenceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(images);
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(handle.IsClosed, this);
            CheckBatchCount(images.Count);
            var timer = Stopwatch.StartNew();
            var nativeImages = new NativeImage[images.Count];
            for (int i = 0; i < images.Count; ++i)
            {
                var image = images[i] ?? throw new ArgumentException("图像不能为 null。", nameof(images));
                ValidateImageBuffer(image.Width, image.Height, image.Stride, long.MaxValue);
                if (image.Pixels == IntPtr.Zero)
                    throw new ArgumentException("图像指针不能为空。", nameof(images));
                nativeImages[i] = new()
                {
                    Pixels = image.Pixels,
                    Width = image.Width,
                    Height = image.Height,
                    Stride = image.Stride
                };
            }

            options ??= new();
            var settings = new NativeOptions
            {
                Confidence = options.Confidence,
                IoU = options.IoU,
                ClassAgnostic = options.ClassAgnostic ? 1 : 0,
                MaxDetections = options.MaxDetections
            };
            Native.Check(Native.InferBatch(handle, nativeImages, images.Count, settings, out var batch));
            if (batch.Count != images.Count || batch.Items == IntPtr.Zero || batch.EnqueueCount != 1)
                throw new InvalidOperationException("原生批量结果数量或执行次数不符合契约。");
            var nativeResults = (NativeResult*)batch.Items;
            var objects = new IReadOnlyList<VisionObject>[batch.Count];
            // 锁必须覆盖整批所有结果的复制；下一次 Detect/DetectBatch 会复用原生容器。
            for (int i = 0; i < objects.Length; ++i)
                objects[i] = CopyObjects(nativeResults[i]);
            var timing = new Timing(
                batch.Preprocess,
                batch.Inference,
                batch.Postprocess,
                batch.Total,
                timer.Elapsed.TotalMilliseconds);
            return new(objects.Select(items => new Prediction(items, timing)).ToArray(), timing, batch.EnqueueCount);
        }
    }

    /// <summary>托管像素重载；仅在同步调用期间固定数组，不复制输入，不把 GC 指针保留到返回后。</summary>
    public BatchPrediction DetectBatch(IReadOnlyList<BgrImage> images, InferenceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(images);
        CheckBatchCount(images.Count);
        var pins = new GCHandle[images.Count];
        var views = new BgrImageView[images.Count];
        try
        {
            for (int i = 0; i < images.Count; ++i)
            {
                var image = images[i] ?? throw new ArgumentException("图像不能为 null。", nameof(images));
                ArgumentNullException.ThrowIfNull(image.Pixels);
                ValidateImageBuffer(image.Width, image.Height, image.Stride, image.Pixels.LongLength);
                pins[i] = GCHandle.Alloc(image.Pixels, GCHandleType.Pinned);
                views[i] = new(pins[i].AddrOfPinnedObject(), image.Width, image.Height, image.Stride);
            }

            return DetectBatch(views, options);
        }
        finally
        {
            foreach (var pin in pins)
                if (pin.IsAllocated)
                    pin.Free();
        }
    }

    /// <summary>仅接受模型范围内的数量；自动拆批和尾批补齐由业务层决定。</summary>
    private void CheckBatchCount(int count)
    {
        if (count < Batch.Min || count > Batch.Max)
            throw new ArgumentOutOfRangeException(nameof(count), $"当前 engine 支持 batch {Batch.Min}..{Batch.Max}，收到 {count}；需要更大范围请重新导出。");
    }
}
