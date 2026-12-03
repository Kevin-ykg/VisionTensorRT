using VisionWpf;

/// <summary>用受控阻塞验证前台优先和销毁顺序；不依赖 GPU 速度或 SDK 内部锁。</summary>
internal static class IdleInferenceWarmupChecks
{
    /// <summary>让一轮预热停在可控事件上，再验证前台等待、关闭开关及 Dispose 的先后顺序。</summary>
    internal static async Task RunAsync()
    {
        int checks = 0;
        var timeout = TimeSpan.FromSeconds(5);

        void Check(bool value, string message)
        {
            if (!value)
                throw new InvalidOperationException(message);
            checks++;
        }

        using var release = new ManualResetEventSlim();
        var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int calls = 0;
        Exception? failure = null;
        var worker = new IdleInferenceWarmup(() =>
        {
            Interlocked.Increment(ref calls);
            entered.TrySetResult();
            if (!release.Wait(timeout))
                throw new TimeoutException("受控预热未释放。");
        }, true, ex => failure = ex, TimeSpan.FromMilliseconds(1));
        try
        {
            await Task.Delay(150);
            Check(calls == 0, "构造时应暂停，不得抢占模型初始化。");
            worker.Resume();
            await entered.Task.WaitAsync(timeout);
            var waiting = worker.WaitForIdleAsync();
            Check(!waiting.IsCompleted, "前台必须等待正在执行的预热返回。");
            release.Set();
            await waiting.WaitAsync(timeout);
            int pausedCalls = calls;
            await Task.Delay(100);
            Check(calls == pausedCalls && worker.CompletedPulses == calls, "前台工作期间不可再预热。");
            worker.SetEnabled(false);
            worker.Resume();
            await Task.Delay(150);
            Check(calls == pausedCalls, "关闭开关后不得继续占用 GPU。");
            worker.SetEnabled(true);
            await WaitUntilAsync(() => Volatile.Read(ref calls) > pausedCalls, timeout);
            await worker.WaitForIdleAsync().WaitAsync(timeout);
            Check(calls > pausedCalls, "重新开启后应恢复预热。");
            Check(failure is null, "正常暂停/恢复不应产生故障。");
        }
        finally
        {
            release.Set();
            await worker.DisposeAsync().AsTask().WaitAsync(timeout);
        }

        int afterDispose = calls;
        worker.Resume();
        await worker.DisposeAsync();
        await Task.Delay(50);
        Check(calls == afterDispose, "销毁后不得再访问模型，重复销毁应安全。");

        using var finish = new ManualResetEventSlim();
        var running = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var closing = new IdleInferenceWarmup(() =>
        {
            running.TrySetResult();
            if (!finish.Wait(timeout))
                throw new TimeoutException();
        }, true, _ => { });
        closing.Resume();
        await running.Task.WaitAsync(timeout);
        var dispose = closing.DisposeAsync().AsTask();
        try
        {
            Check(!dispose.IsCompleted, "退出必须等待当前 CUDA 调用完成，不能提前释放模型。");
        }
        finally
        {
            finish.Set();
            await dispose.WaitAsync(timeout);
        }

        var reported = new TaskCompletionSource<Exception>(TaskCreationOptions.RunContinuationsAsynchronously);
        int failedCalls = 0;
        await using var broken = new IdleInferenceWarmup(() =>
        {
            Interlocked.Increment(ref failedCalls);
            throw new IOException("synthetic warmup failure");
        }, true, ex => reported.TrySetResult(ex));
        broken.Resume();
        var error = await reported.Task.WaitAsync(timeout);
        await broken.WaitForIdleAsync().WaitAsync(timeout);
        broken.Resume();
        await Task.Delay(100);
        Check(error is IOException && failedCalls == 1, "故障应报告并停止，不能后台反复调用损坏的 context。");
        Console.WriteLine($"Idle warmup lifecycle checks passed: {checks}");
    }

    private static async Task WaitUntilAsync(Func<bool> condition, TimeSpan timeout)
    {
        using var cancellation = new CancellationTokenSource(timeout);
        while (!condition())
            await Task.Delay(5, cancellation.Token);
    }
}
