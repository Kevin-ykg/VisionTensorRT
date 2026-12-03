using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using 星光猫YOLO11;

if (args.Length < 4)
{
    Console.WriteLine("LegacyBaseline <onnx> <image> <task> <output-json> [iterations]");
    return 2;
}

// 原版只读基准入口：选择同一 NVIDIA 适配器，避免与新项目在不同 GPU 上比较。
int gpu = Adapters.Nvidia();
if (gpu < 0)
    throw new Exception("No NVIDIA DXGI adapter found");
object instance = args[2] switch
{
    "detect" => new YOLO11_Detection(args[0], gpu),
    "classify" => new YOLO11_Cls(args[0], gpu),
    "segment" => new YOLO11_Seg(args[0], gpu),
    "pose" => new YOLO11_Pose(args[0], gpu),
    "obb" => new YOLO11_Obb(args[0], gpu),
    _ => throw new ArgumentException("task")
};
using var source = new Bitmap(args[1]);
using var image = new Bitmap(source.Width, source.Height, System.Drawing.Imaging.PixelFormat.Format24bppRgb);
using (var graphics = Graphics.FromImage(image))
    graphics.DrawImageUnscaled(source, 0, 0);
var method = instance.GetType().GetMethod("Detect")!;
object[] parameters = args[2] == "classify" ? [image, .25f] : [image, .25f, .45f, false];
int count = 0;
var times = new List<double>();
int iterations = args.Length > 4 ? int.Parse(args[4]) : 30;
// 前五次仅预热；正式计时包含旧 Detect 的处理，排除图片解码和可视化。
for (int i = -5; i < iterations; i++)
{
    var watch = Stopwatch.StartNew();
    var objects = (List<YOLOData>)method.Invoke(instance, parameters)!;
    watch.Stop();
    count = objects.Count;
    foreach (var item in objects)
        item.mask?.Dispose();
    if (i >= 0)
        times.Add(watch.Elapsed.TotalMilliseconds);
}

// 原类没有 IDisposable；仅在本基准中通过反射释放内部 session，不改动原项目。
(instance.GetType()
    .GetField("inference", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(instance) as IDisposable)?.Dispose();
times.Sort();
var report = new
{
    Task = args[2],
    Onnx = args[0],
    Image = args[1],
    GpuIndex = gpu,
    Frames = iterations,
    Count = count,
    P50 = times[(int)Math.Ceiling(.5 * (times.Count - 1))],
    P95 = times[(int)Math.Ceiling(.95 * (times.Count - 1))],
    Scope = "Original Detect() unchanged; excludes image decoding and rendering. Preprocessing differs from new pipeline."
};
Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(args[3]))!);
File.WriteAllText(args[3], JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
Console.WriteLine(JsonSerializer.Serialize(report));
return 0;

static class Adapters
{
    [DllImport("dxgi")]
    static extern int CreateDXGIFactory1(ref Guid iid, out IntPtr factory);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    delegate int Enumerate(IntPtr self, uint index, out IntPtr adapter);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    delegate int Description(IntPtr self, out Desc description);

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct Desc
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string Name;
        public uint Vendor, Device, SubSystem, Revision;
        public UIntPtr DedicatedVideo, DedicatedSystem, Shared;
        public long Luid;
        public uint Flags;
    }

    /// <summary>枚举 DXGI 适配器并返回 NVIDIA 索引；COM 接口在每层 finally 中配对释放。</summary>
    public static int Nvidia()
    {
        var guid = new Guid("770aae78-f26f-4dba-a829-253c83d1b387");
        Marshal.ThrowExceptionForHR(CreateDXGIFactory1(ref guid, out var f));
        try
        {
            var enumerate = Marshal.GetDelegateForFunctionPointer<Enumerate>(Marshal.ReadIntPtr(Marshal.ReadIntPtr(f), 12 * IntPtr.Size));
            for (uint i = 0; enumerate(f, i, out var a) == 0; i++)
                try
                {
                    var get = Marshal.GetDelegateForFunctionPointer<Description>(Marshal.ReadIntPtr(Marshal.ReadIntPtr(a), 10 * IntPtr.Size));
                    Marshal.ThrowExceptionForHR(get(a, out var d));
                    if (d.Vendor == 0x10de)
                        return (int)i;
                }
                finally
                {
                    Marshal.Release(a);
                }

            return -1;
        }
        finally
        {
            Marshal.Release(f);
        }
    }
}
