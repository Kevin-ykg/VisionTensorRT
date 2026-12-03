using System.Text.Json;

namespace VisionSdk;

/// <summary>离线导出生成的模型说明；它与 engine 哈希绑定，不用于覆盖模型真实张量形状。</summary>
public sealed record ModelContract
{
    public int SchemaVersion { get; init; }

    public string Name { get; init; } = "";

    /// <summary>任务标识：detect/classify/segment/pose/obb；由离线 ONNX 元数据生成。</summary>
    public string Task { get; init; } = "";

    /// <summary>相对本 JSON 的 engine 路径；SDK 加载时核验 EngineSha256。</summary>
    public string Engine { get; init; } = "";

    public string EngineSha256 { get; init; } = "";

    /// <summary>构建精度策略标签（如 fp16）；不保证每层都使用该精度，也不改变 FP32 I/O。</summary>
    public string Precision { get; init; } = "";

    /// <summary>raw head 为 BCN/BNC，分类为 BC；B 是 batch，C 是特征数，N 是候选数。</summary>
    public string Layout { get; init; } = "";

    public string Preprocessing { get; init; } = "";

    /// <summary>旧 schema=1 文件省略此项时默认固定 1；schema=2 用于批量模型。</summary>
    public BatchProfile Batch { get; init; } = new();

    /// <summary>零基类别编号对应的标签；数组顺序须与训练时类别顺序一致。</summary>
    public string[] Labels { get; init; } = [];

    /// <summary>模型固定输入宽度，单位像素；不是待检测原图宽度。</summary>
    public int Width { get; init; }

    /// <summary>模型固定输入高度，单位像素；前处理会将原图缩放到该输入空间。</summary>
    public int Height { get; init; }

    /// <summary>每个目标的关键点数量；只有 pose 使用，不是当前检测到的目标数。</summary>
    public int KeypointCount { get; init; }

    /// <summary>每点 2 表示 x/y，3 表示 x/y/置信度；二维点的置信度由 SDK 约定为 1。</summary>
    public int KeypointDimensions { get; init; }

    /// <summary>每项两个零基关键点索引，只用于绘制连线，不改变姿态模型输出。</summary>
    public int[][] Skeleton { get; init; } = [];

    /// <summary>分割 prototype 的通道数 M，与每个 anchor 的掩膜系数数量一致。</summary>
    public int MaskChannels { get; init; }

    /// <summary>当前仅接受 raw head；此标志为 true 时拒绝初始化，不跳过原生 NMS。</summary>
    public bool EmbeddedNms { get; init; }

    /// <summary>解析并验证离线模型元数据；格式通过只代表契约合法，engine 哈希与实际张量由后续初始化继续校验。</summary>
    public static ModelContract Load(string path)
    {
        var model = JsonSerializer.Deserialize<ModelContract>(File.ReadAllText(path), JsonOptions)
            ?? throw new InvalidDataException("模型说明文件为空。");
        // JSON 显式 null 会绕过属性初始值，必须在访问 Length / Any 之前验证。
        if (model.SchemaVersion is not (1 or 2) ||
            model.EmbeddedNms ||
            model.Labels is null ||
            model.Labels.Length is < 1 or > 100000)
            throw new InvalidDataException("模型契约版本或输出格式不受支持。");
        // 判定按 schema/输出、batch、任务形状、engine、任务扩展字段的顺序进行；先报更外层的契约错误。
        if (model.Batch is null ||
            model.Batch.Min < 1 ||
            model.Batch.Max > 64 ||
            model.Batch.Min > model.Batch.Opt ||
            model.Batch.Opt > model.Batch.Max ||
            (!model.Batch.Dynamic &&
                (model.Batch.Min != model.Batch.Opt || model.Batch.Opt != model.Batch.Max)) ||
            (model.SchemaVersion == 1 && model.Batch != new BatchProfile()))
            throw new InvalidDataException("Batch 契约无效，应满足 1 ≤ min ≤ opt ≤ max ≤ 64；固定 batch 三值须相同。");
        if (model.Task is not ("detect" or "classify" or "segment" or "pose" or "obb") ||
            model.Width is < 1 or > 8192 ||
            model.Height is < 1 or > 8192 ||
            (model.Task == "classify"
                ? model.Layout != "BC" || model.Width != model.Height
                : model.Layout is not ("BCN" or "BNC")))
            throw new InvalidDataException("模型任务、输入尺寸或输出布局不受支持。");
        if (string.IsNullOrWhiteSpace(model.Engine) ||
            model.EngineSha256 is null ||
            model.EngineSha256.Length != 64 ||
            !model.EngineSha256.All(Uri.IsHexDigit))
            throw new InvalidDataException("缺少有效 engine 文件名或 SHA256，请使用导出工具生成完整模型。");
        if (model.Task == "pose" && (model.KeypointCount is < 1 or > 512 || model.KeypointDimensions is not (2 or 3)))
            throw new InvalidDataException("关键点数量或维度不受支持。");
        if (model.Task == "segment" && (model.MaskChannels is < 1 or > 1024))
            throw new InvalidDataException("分割原型通道数不受支持。");
        if (model.Preprocessing != (model.Task == "classify" ? "center-crop-bilinear" : "letterbox-bilinear-114"))
            throw new InvalidDataException("模型前处理约定不受支持。");
        if (model.Skeleton is null || model.Skeleton.Any(
            edge => edge is null || edge.Length != 2 || edge.Any(index => index < 0 || index >= model.KeypointCount)))
            throw new InvalidDataException("关键点连线索引无效。");
        if (model.Labels.Any(label => label is null || label.Contains('\0')))
            throw new InvalidDataException("类别名称不能为 null 或包含 NUL。");
        return model;
    }

    public static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true
    };
}
