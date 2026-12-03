namespace VisionSdk;

/// <summary>实例分割：Objects 中每个目标包含矩形框和 Mask ROI。</summary>
public sealed class Segmenter : VisionModel
{
    /// <summary>加载模型 JSON 及其关联的 TensorRT engine，初始化该任务的 C++ 对象。</summary>
    public Segmenter(string manifest, RuntimeSettings runtime) : base(manifest, runtime, "segment")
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
