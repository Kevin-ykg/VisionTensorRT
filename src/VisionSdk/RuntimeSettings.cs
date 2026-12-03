using System.Text.Json;

namespace VisionSdk;

/// <summary>
/// 进程运行库路径；
/// 模型权重/标签属于 ModelContract，此配置只选择 native、TensorRT 和 CUDA。
/// </summary>
public sealed record RuntimeSettings(string NativeLibrary, string TensorRtLibrary, string CudaBin)
{
    /// <summary>
    /// 按配置所在目录解析相对路径，并优先选用当前程序输出目录的同配置 Native DLL，避免 Debug/Release 混载。
    /// </summary>
    public static RuntimeSettings Load(string path)
    {
        var settings = JsonSerializer.Deserialize<RuntimeSettings>(File.ReadAllText(path), ModelContract.JsonOptions) ?? throw new InvalidDataException("运行环境配置为空。");
        var root = Path.GetDirectoryName(Path.GetFullPath(path))!;

        string Resolve(string value) => Path.GetFullPath(value, root);
        // VS 构建会复制当前配置的 DLL/PDB；优先使用它，保证 Debug 调试加载对应的原生符号。
        var localNative = Path.Combine(AppContext.BaseDirectory, "VisionNative.dll");
        return settings with
        {
            NativeLibrary = File.Exists(localNative) ? localNative : Resolve(settings.NativeLibrary),
            TensorRtLibrary = Resolve(settings.TensorRtLibrary),
            CudaBin = Resolve(settings.CudaBin)
        };
    }
}
