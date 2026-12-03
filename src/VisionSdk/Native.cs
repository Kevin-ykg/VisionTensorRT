using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace VisionSdk;

// 这些字段必须与 native/include/vision_api.h 同序同宽；不可用 bool 替换 ABI 的 int。
[StructLayout(LayoutKind.Sequential)]
internal struct NativeConfig
{
    public int Size,
        Version,
        Task,
        Width,
        Height,
        Classes,
        Layout,
        Keypoints,
        KeypointDimensions,
        MaskChannels,
        MaxDetections,
        Device;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeOptions
{
    public float Confidence, IoU;
    public int ClassAgnostic, MaxDetections;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeObject
{
    public float Cx, Cy, Width, Height, Confidence, Angle;
    public int ClassId, PointOffset, PointCount, MaskOffset, MaskX, MaskY, MaskWidth, MaskHeight;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativePoint
{
    public float X, Y, Confidence;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeRenderOptions
{
    public int Size, Version;
    public float LineWidth, FontSize, MaskOpacity, KeypointThreshold;
    public int ShowLabels, ShowConfidence;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeSkeletonEdge
{
    public int From, To;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeResult
{
    public IntPtr Objects, Points, Masks;
    public int Count, PointCount, MaskBytes, Reserved;
    public double Preprocess, Inference, Postprocess, Total;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeBatchInfo
{
    public int Size, Version, Min, Opt, Max, Dynamic;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeImage
{
    public IntPtr Pixels;
    public int Width, Height, Stride, Reserved;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NativeBatchResult
{
    public IntPtr Items;
    public int Count, EnqueueCount;
    public double Preprocess, Inference, Postprocess, Total;
}

// SafeHandle 为异常/遗漏 Dispose 兜底；正常用 using，以免 GPU 内存等待 GC 才释放。
internal sealed class ModelHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    /// <summary>接管 vt_create 返回的非空句柄；正常通过 Dispose 及时释放 GPU 内存。</summary>
    public ModelHandle(IntPtr pointer) : base(true) => SetHandle(pointer);

    /// <summary>
    /// SafeHandle 最终释放入口；
    /// Native.Destroy 不抛跨 ABI 异常，SDK gate 保证调用已结束。
    /// </summary>
    protected override bool ReleaseHandle()
    {
        Native.Destroy(handle);
        return true;
    }
}

internal static class Native
{
    private static readonly object Gate = new();
    private static IntPtr library;
    private static RuntimeSettings? settings;

    // 搜索目录注册在进程生命周期内保留，避免运行中卸载其他模型依赖的 DLL。
    /// <summary>进程内只接受一套 DLL 路径；注册依赖目录、加载原生库并核验 ABI，再允许模型创建。</summary>
    public static void Configure(RuntimeSettings config)
    {
        lock (Gate)
        {
            if (settings is not null)
            {
                if (settings != config)
                    throw new InvalidOperationException("同一进程只能使用一套原生运行库配置。");
                return;
            }

            foreach (var file in new[]
            {
                config.NativeLibrary,
                config.TensorRtLibrary
            })
                if (!Path.IsPathFullyQualified(file) || !File.Exists(file))
                    throw new FileNotFoundException("找不到原生运行库", file);
            if (!Directory.Exists(config.CudaBin))
                throw new DirectoryNotFoundException(config.CudaBin);
            if (AddDllDirectory(config.CudaBin) == IntPtr.Zero ||
                AddDllDirectory(Path.GetDirectoryName(config.TensorRtLibrary)!) == IntPtr.Zero)
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
            library = LoadLibraryEx(config.NativeLibrary, IntPtr.Zero, 0x00000100 | 0x00001000);
            if (library == IntPtr.Zero)
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error(), "无法加载 VisionNative 及其 CUDA 依赖。");
            NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, Resolve);
            settings = config;
            if (Abi() != 1 ||
                Marshal.SizeOf<NativeConfig>() != 48 ||
                Marshal.SizeOf<NativeObject>() != 56 ||
                Marshal.SizeOf<NativeResult>() != 72)
                throw new InvalidOperationException("托管/原生 ABI 不匹配。");
        }
    }

    /// <summary>仅为本 SDK 的 VisionNative 导入返回已验证句柄；其他库交还默认解析器。</summary>
    private static IntPtr Resolve(string name, Assembly assembly, DllImportSearchPath? path) => name == "VisionNative"
        ? library
        : IntPtr.Zero;

    /// <summary>原生调用非零时立即复制当前线程的 UTF-8 错误，防止后续调用覆盖错误内容。</summary>
    internal static void Check(int code)
    {
        if (code != 0)
            throw new InvalidOperationException(Marshal.PtrToStringUTF8(LastError()) ?? "原生推理失败。");
    }

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr AddDllDirectory(string path);

    [DllImport("kernel32", EntryPoint = "LoadLibraryExW", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr LoadLibraryEx(string file, IntPtr reserved, uint flags);

    /// <summary>
    /// 同步加载纯 engine；
    /// 路径使用 UTF-16，成功后 out handle 交由 ModelHandle 管理。
    /// </summary>
    [DllImport("VisionNative", EntryPoint = "vt_create", CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Unicode)]
    internal static extern int Create(string engine, string runtime, in NativeConfig config, out IntPtr handle);

    /// <summary>同步推理后返回借用结果；输入在返回前不可释放，输出应立即复制为托管对象。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_infer", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int Infer(
        ModelHandle handle,
        IntPtr pixels,
        int width,
        int height,
        int stride,
        in NativeOptions options,
        out NativeResult result);

    /// <summary>images 数组只描述借用像素；一批内每张图可以使用不同原始尺寸/stride。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_infer_batch", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int InferBatch(
        ModelHandle handle,
        [In] NativeImage[] images,
        int count,
        in NativeOptions options,
        out NativeBatchResult result);

    /// <summary>读取真实 engine profile；info 的 Size/Version 必须由 SDK 预先填写。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_get_batch_info", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int GetBatchInfo(ModelHandle handle, ref NativeBatchInfo info);

    /// <summary>释放 handle 及 GPU 资源；调用方必须保证其他调用已结束。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_destroy", CallingConvention = CallingConvention.Cdecl)]
    internal static extern void Destroy(IntPtr handle);

    /// <summary>读取当前线程错误文本，不拥有返回指针，也不能缓存该指针。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_last_error", CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr LastError();

    /// <summary>读取 C ABI 版本，与结构体大小一起防止托管/原生库混用。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_abi_version", CallingConvention = CallingConvention.Cdecl)]
    private static extern int Abi();

    /// <summary>保存当前活动 batch 的 FP32 张量，仅供诊断/回归使用。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_dump_tensors", CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Unicode)]
    internal static extern int Dump(ModelHandle handle, string directory);

    /// <summary>同步绘制到独立目标缓冲；labels/edges/result 的指针均需保活至调用返回。</summary>
    [DllImport("VisionNative", EntryPoint = "vt_generate_image", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int GenerateImage(
        ModelHandle handle,
        IntPtr pixels,
        int width,
        int height,
        int stride,
        in NativeResult result,
        IntPtr labels,
        int labelChars,
        IntPtr edges,
        int edgeCount,
        in NativeRenderOptions options,
        IntPtr destination,
        int destinationStride);
}
