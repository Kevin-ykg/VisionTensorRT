namespace VisionWpf;

/// <summary>
/// 本地视频实际处理吞吐率。调用者使用 Stopwatch 的单调时间：解码前开始，
/// 只统计已交付 UI、且在开启保存时已完成编码/JSON 的真实帧。最终平均值包含缓存排空与封装校验。
/// 关闭保存时统计解码、推理、绘图与 UI 交付；两种模式均不含另存为复制。
/// 它不是源视频标称帧率，也不是 1000 / 推理毫秒。
/// 本类不依赖 WPF 或 GPU，便于用可控时间验证统计口径。
/// </summary>
internal sealed class VideoFrameRateMeter
{
    private double windowStart;
    private double lastTime;
    private long windowFrames;

    public long Frames { get; private set; }

    public double FramesPerSecond { get; private set; }

    public double AverageFramesPerSecond => lastTime > 0 ? Frames / lastTime : 0;

    /// <param name = "elapsedSeconds">从第一帧解码前起算的秒数，必须单调递增。</param>
    /// <returns>是否更新了最近半秒窗口的 FPS。</returns>
    /// <remarks>每真实帧交付后调用一次；累计平均值按总时间计算，最近窗口至少 0.5 秒，输入必须单调且有限。</remarks>
    public bool CompleteFrame(double elapsedSeconds)
        => UpdateCompleted(checked(Frames + 1), elapsedSeconds);

    /// <summary>
    /// 并行处理时一次提交累计完成数，可保持不变或增加多帧。调用者取 UI/缓存完成数的较小值，
    /// 不能传入已入队数；本计时器始终只由处理线程更新，不与编码线程共享可变计时状态。
    /// </summary>
    public bool UpdateCompleted(long completedFrames, double elapsedSeconds)
    {
        if (completedFrames < Frames)
            throw new ArgumentOutOfRangeException(nameof(completedFrames));
        if (!double.IsFinite(elapsedSeconds) || elapsedSeconds < lastTime || elapsedSeconds < 0)
            throw new ArgumentOutOfRangeException(nameof(elapsedSeconds));
        windowFrames += completedFrames - Frames;
        Frames = completedFrames;
        lastTime = elapsedSeconds;
        var duration = elapsedSeconds - windowStart;
        if (duration < 0.5)
            return false;
        FramesPerSecond = windowFrames / duration;
        windowStart = elapsedSeconds;
        windowFrames = 0;
        return true;
    }

    /// <summary>
    /// 传入完整结束时间时将最终 FPS 设为全段平均，包含消费者排空及容器校验。
    /// 不传时间的顺序调用兼容原窗口统计；短视频同样获得可用值。
    /// </summary>
    public void Finish(double? elapsedSeconds = null)
    {
        if (elapsedSeconds.HasValue)
        {
            if (!double.IsFinite(elapsedSeconds.Value) || elapsedSeconds.Value < lastTime)
                throw new ArgumentOutOfRangeException(nameof(elapsedSeconds));
            lastTime = elapsedSeconds.Value;
        }

        if (elapsedSeconds.HasValue || windowStart == 0)
            FramesPerSecond = AverageFramesPerSecond;
    }
}
