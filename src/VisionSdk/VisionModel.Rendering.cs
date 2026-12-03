using System.Runtime.InteropServices;

namespace VisionSdk;

public abstract partial class VisionModel
{
    /// <summary>
    /// 由对应 C++ 任务绘图，返回独立 BGR24 图像。不重新推理、不修改输入；
    /// 允许在下一次 Detect 后重绘先前保存的 Prediction。
    /// </summary>
    public unsafe BgrImage GenerateImage(
        byte[] bgr,
        int width,
        int height,
        int stride,
        Prediction prediction,
        RenderOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(bgr);
        ValidateImageBuffer(width, height, stride, bgr.LongLength);
        fixed (byte* pointer = bgr)
            return GenerateImage((IntPtr)pointer, width, height, stride, prediction, options);
    }

    /// <summary>输入指针必须可读 (height-1)*stride+width*3 字节，调用期间保持有效。</summary>
    public unsafe BgrImage GenerateImage(
        IntPtr bgr,
        int width,
        int height,
        int stride,
        Prediction prediction,
        RenderOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(prediction);
        ValidateImageBuffer(width, height, stride, long.MaxValue);
        if (bgr == IntPtr.Zero)
            throw new ArgumentException("图像指针为空。", nameof(bgr));
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(handle.IsClosed, this);
            options ??= new();
            if (prediction.Objects.Count > 1000)
                throw new ArgumentException("结果数量超过 1000。", nameof(prediction));
            // 展平托管副本为连续 ABI 数组；仅在这次同步调用期间固定内存。
            var objects = new NativeObject[prediction.Objects.Count];
            var points = new List<NativePoint>();
            int maskBytes = 0;
            foreach (var item in prediction.Objects)
                if (item.Mask is { } mask)
                {
                    if (mask.Width < 0 || mask.Height < 0 || mask.Pixels.Length != checked(mask.Width * mask.Height))
                        throw new ArgumentException("掩膜尺寸与数组长度不一致。", nameof(prediction));
                    maskBytes = checked(maskBytes + mask.Pixels.Length);
                    if (maskBytes > 256 * 1024 * 1024)
                        throw new ArgumentException("掩膜超过 256 MiB。", nameof(prediction));
                }

            var masks = new byte[maskBytes];
            int maskOffset = 0;
            for (int i = 0; i < objects.Length; ++i)
            {
                var item = prediction.Objects[i];
                if (item.ClassId < 0 || item.ClassId >= Contract.Labels.Length)
                    throw new ArgumentException("类别编号超出模型契约。", nameof(prediction));
                if (item.Keypoints.Count > 512)
                    throw new ArgumentException("单个结果的关键点超过 512。", nameof(prediction));
                var native = new NativeObject
                {
                    Cx = item.CenterX,
                    Cy = item.CenterY,
                    Width = item.Width,
                    Height = item.Height,
                    Confidence = item.Confidence,
                    Angle = item.Angle,
                    ClassId = item.ClassId,
                    PointOffset = points.Count,
                    PointCount = item.Keypoints.Count,
                    MaskOffset = -1
                };
                foreach (var point in item.Keypoints)
                    points.Add(new NativePoint { X = point.X, Y = point.Y, Confidence = point.Confidence });
                if (item.Mask is { } mask)
                {
                    native.MaskOffset = maskOffset;
                    native.MaskX = mask.X;
                    native.MaskY = mask.Y;
                    native.MaskWidth = mask.Width;
                    native.MaskHeight = mask.Height;
                    mask.Pixels.CopyTo(masks, maskOffset);
                    maskOffset += mask.Pixels.Length;
                }

                objects[i] = native;
            }

            var pointArray = points.ToArray();
            var edges = Contract.Skeleton.Select(edge => new NativeSkeletonEdge { From = edge[0], To = edge[1] }).ToArray();
            string labels = string.Join('\0', Contract.Labels) + '\0';
            int outputStride = checked((width * 3 + 3) & ~3);
            var output = new byte[checked(outputStride * height)];
            var settings = new NativeRenderOptions
            {
                Size = Marshal.SizeOf<NativeRenderOptions>(),
                Version = 1,
                LineWidth = options.LineWidth,
                FontSize = options.FontSize,
                MaskOpacity = options.MaskOpacity,
                KeypointThreshold = options.KeypointThreshold,
                ShowLabels = options.ShowLabels ? 1 : 0,
                ShowConfidence = options.ShowConfidence ? 1 : 0
            };
            fixed (NativeObject* objectPointer = objects)
            fixed (NativePoint* pointPointer = pointArray)
            fixed (byte* maskPointer = masks)
            fixed (NativeSkeletonEdge* edgePointer = edges)
            fixed (char* labelPointer = labels)
            fixed (byte* outputPointer = output)
            {
                var result = new NativeResult
                {
                    Objects = (IntPtr)objectPointer,
                    Count = objects.Length,
                    Points = (IntPtr)pointPointer,
                    PointCount = pointArray.Length,
                    Masks = (IntPtr)maskPointer,
                    MaskBytes = masks.Length
                };
                Native.Check(
                    Native.GenerateImage(
                    handle,
                    bgr,
                    width,
                    height,
                    stride,
                    result,
                    (IntPtr)labelPointer,
                    labels.Length,
                    (IntPtr)edgePointer,
                    edges.Length,
                    settings,
                    (IntPtr)outputPointer,
                    outputStride));
            }

            return new(output, width, height, outputStride);
        }
    }

    /// <summary>验证 BGR24 尺寸、正 stride、所需可读字节和容量上限；指针重载无法探测实际内存页是否可读。</summary>
    private static void ValidateImageBuffer(int width, int height, int stride, long bufferLength)
    {
        if (width <= 0 ||
            height <= 0 ||
            width > 16384 ||
            height > 16384 ||
            stride < checked(width * 3) ||
            (long)width * height * 3 > 256L * 1024 * 1024 ||
            bufferLength < checked((long)(height - 1) * stride + width * 3))
            throw new ArgumentException("BGR 图像尺寸、行跨度或缓冲区长度无效。");
    }
}
