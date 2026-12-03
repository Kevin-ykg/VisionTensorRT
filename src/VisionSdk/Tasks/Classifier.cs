namespace VisionSdk;

/// <summary>图像分类：Objects 按置信度排序，读取 Label / Confidence；不使用矩形框。</summary>
public sealed class Classifier : VisionModel
{
    /// <summary>加载模型 JSON 及其关联的 TensorRT engine，初始化该任务的 C++ 对象。</summary>
    public Classifier(string manifest, RuntimeSettings runtime) : base(manifest, runtime, "classify")
    {
    }

    /// <summary>输入 BGR24 图像。返回完整托管结果，可在这里设置任务级断点。</summary>
    public override Prediction Detect(byte[] bgr, int width, int height, int stride, InferenceOptions? options = null)
    {
        return Infer(bgr, width, height, stride, options);
    }

    /// <summary>输入 BGR24 指针；内存必须在调用返回前保持有效。stride 为每行字节数。</summary>
    public override Prediction Detect(IntPtr bgr, int width, int height, int stride, InferenceOptions? options = null)
    {
        return Infer(bgr, width, height, stride, options);
    }
}
