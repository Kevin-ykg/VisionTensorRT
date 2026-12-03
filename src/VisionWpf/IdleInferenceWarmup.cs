using System.Diagnostics;

namespace VisionWpf;

/// <summary>
/// 空闲时维持模型热态。只有一个后台消费者；前台操作先暂停并等待在途预热结束，
/// 所以不会与真实图片/视频争用同一个 TensorRT context，也不会把预热结果交给界面。
/// </summary>
internal sealed class IdleInferenceWarmup : IAsyncDisposable
{
    private readonly Action pulse;
    private readonly Action<Exception> reportFailure;
    private readonly TimeSpan interval;
    private readonly SemaphoreSlim gate = new(1, 1);
    private readonly CancellationTokenSource stop = new();
    private readonly Task worker;
    private volatile bool enabled;
    private volatile bool paused = true;
    private int boostRequested;
    private long completedPulses;
    private Task? disposal;

    /// <summary>构造时暂停；持有模型的 UI 编排层在进入空闲后调用 Resume。</summary>
    internal IdleInferenceWarmup(Action pulse, bool enabled, Action<Exception> reportFailure, TimeSpan? interval = null)
    {
        this.pulse = pulse;
        this.enabled = enabled;
        this.reportFailure = reportFailure;
        this.interval = interval ?? TimeSpan.FromMilliseconds(10);
        if (this.interval <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(interval));
        worker = Task.Run(RunAsync);
    }

    internal long CompletedPulses => Interlocked.Read(ref completedPulses);

    /// <summary>关闭后不再提交新预热；已经提交的同步推理允许正常结束。</summary>
    internal void SetEnabled(bool value)
    {
        if (value && !enabled)
            Interlocked.Exchange(ref boostRequested, 1);
        enabled = value;
    }

    /// <summary>立即阻止下一次预热。前台访问模型前还必须 await WaitForIdleAsync。</summary>
    internal void Pause() => paused = true;

    /// <summary>由 UI 线程在前台工作全部结束后恢复；停用或销毁后不会提交 GPU 工作。</summary>
    internal void Resume() => paused = false;

    /// <summary>只等待当前一轮预热，不等待整个预热周期；此等待须计入图片真实响应时间。</summary>
    internal async Task WaitForIdleAsync()
    {
        Pause();
        await gate.WaitAsync();
        gate.Release();
    }

    /// <summary>调度间隔从上一轮完成后计算，不排队补发错过的周期；故障后退出而非无限重试。</summary>
    private async Task RunAsync()
    {
        var boost = new Stopwatch();
        try
        {
            while (!stop.IsCancellationRequested)
            {
                await gate.WaitAsync(stop.Token).ConfigureAwait(false);
                try
                {
                    if (enabled && !paused && !stop.IsCancellationRequested)
                    {
                        if (Interlocked.Exchange(ref boostRequested, 0) != 0)
                            boost.Restart();
                        pulse();
                        Interlocked.Increment(ref completedPulses);
                    }
                }
                finally
                {
                    gate.Release();
                }

                // 重新打开开关时短时升温；每一轮都可暂停，不让真实图片等完整的 1 秒。
                if (enabled && !paused && boost.IsRunning && boost.ElapsedMilliseconds < 1000)
                    continue;
                await Task.Delay(enabled && !paused ? interval : TimeSpan.FromMilliseconds(100), stop.Token)
                    .ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested)
        {
        }
        catch (Exception ex)
        {
            reportFailure(ex);
        }
    }

    /// <summary>UI 生命周期调用；必须等待返回后才可销毁其持有的模型。重复销毁复用同一个任务。</summary>
    public ValueTask DisposeAsync() => new(disposal ??= DisposeCoreAsync());

    private async Task DisposeCoreAsync()
    {
        Pause();
        stop.Cancel();
        await worker.ConfigureAwait(false);
        stop.Dispose();
        gate.Dispose();
    }
}
