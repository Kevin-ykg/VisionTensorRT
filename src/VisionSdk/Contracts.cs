namespace VisionSdk;

/// <summary>每次调用可调整的阈值和结果上限；分类 MaxDetections 表示 Top-K。</summary>
/// <param name="Confidence">类别概率阈值 [0,1]，不含额外 objectness 相乘。</param>
/// <param name="IoU">NMS 交并比阈值 [0,1]；分类任务不使用。</param>
/// <param name="ClassAgnostic">为 true 时不同类别之间也参与 NMS；分类任务不使用。</param>
/// <param name="MaxDetections">保留目标数上限；分类任务作为 Top-K。</param>
public sealed record InferenceOptions(float Confidence = 0.25f, float IoU = 0.45f, bool ClassAgnostic = false, int MaxDetections = 100);

/// <summary>原图像素坐标；二维关键点没有可见性输出时置信度为 1。</summary>
public sealed record Keypoint(float X, float Y, float Confidence);

/// <summary>原图矩形 ROI 内的二值掩膜，Pixels 为紧凑逐行 0/255，长度为 Width×Height。</summary>
public sealed record InstanceMask(int X, int Y, int Width, int Height, byte[] Pixels);

/// <summary>框使用原图中心坐标和像素宽高；Angle 为 OBB 弧度，分类无框。数组是托管副本。</summary>
public sealed record VisionObject(
    int ClassId,
    string Label,
    float Confidence,
    float CenterX,
    float CenterY,
    float Width,
    float Height,
    float Angle,
    IReadOnlyList<Keypoint> Keypoints,
    InstanceMask? Mask);

/// <summary>单位毫秒。GPU 事件测前两项；后处理含同步/调度；SDK 总耗时不含解码及绘图。</summary>
public sealed record Timing(
    double PreprocessMs,
    double InferenceMs,
    double PostprocessMs,
    double NativeTotalMs,
    double SdkTotalMs);

/// <summary>一张原图的托管结果副本；可在下一次推理之后继续读取和重绘。</summary>
public sealed record Prediction(IReadOnlyList<VisionObject> Objects, Timing Timing);

/// <summary>单个 engine 的构建能力。运行时每批数量必须在范围内；固定模型 Min=Opt=Max。</summary>
public sealed record BatchProfile(int Min = 1, int Opt = 1, int Max = 1, bool Dynamic = false);

/// <summary>借用的 BGR24 指针。DetectBatch 返回前，调用方必须保活像素并禁止修改/释放。</summary>
/// <param name="Stride">相邻两行首地址的正字节差，至少 Width×3，可包含行填充。</param>
public sealed record BgrImageView(IntPtr Pixels, int Width, int Height, int Stride);

/// <summary>
/// Results 按输入顺序排列，每张图都可独立 GenerateImage。
/// Timing 是整批耗时；Results[i].Timing 也引用整批计时，不能相加或当作单张独立延迟。
/// </summary>
public sealed record BatchPrediction(IReadOnlyList<Prediction> Results, Timing Timing, int EnqueueCount)
{
    public double AmortizedMs => Results.Count == 0 ? 0 : Timing.SdkTotalMs / Results.Count;

    public double ImagesPerSecond => Timing.SdkTotalMs > 0 ? 1000 * Results.Count / Timing.SdkTotalMs : 0;
}

/// <summary>独立拥有像素数组的 BGR24 图像。Stride 包含行填充，保存时不可忽略。</summary>
public sealed record BgrImage(byte[] Pixels, int Width, int Height, int Stride);

/// <summary>尺寸以原图像素为单位；绘图耗时不计入 Detect 返回的推理耗时。</summary>
public sealed record RenderOptions(
    float LineWidth = 2,
    float FontSize = 18,
    float MaskOpacity = 0.35f,
    float KeypointThreshold = 0.5f,
    bool ShowLabels = true,
    bool ShowConfidence = true);
