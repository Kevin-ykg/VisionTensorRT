using System.Text.Json;
using VisionSdk;
using VisionWpf;

/// <summary>验证并发生命周期与真实背压，而非只检查队列内部实现；不需要 GPU。</summary>
internal static class ResultFrameWriterChecks
{
    /// <summary>使用受控阻塞验证背压、排空、取消和异常传递；等待上限只用于识别死锁。</summary>
    internal static async Task RunAsync(string root)
    {
        int checks = 0;
        var timeout = TimeSpan.FromSeconds(10);

        void Check(bool condition, string message)
        {
            if (!condition)
                throw new InvalidOperationException(message);
            checks++;
        }

        async Task RejectAsync<T>(Task task) where T : Exception
        {
            try
            {
                await task.WaitAsync(timeout);
            }
            catch (T)
            {
                checks++;
                return;
            }

            throw new InvalidOperationException($"Expected {typeof(T).Name}");
        }

        ResultFrame Frame(int index) => new(
            new BgrImage([(byte)(index % 256), 2, 3], 1, 1, 3),
            new Prediction([], new Timing(0, 0, 0, 0, 0)), index, 1, 1);

        // 生产者持续送入多帧，完成必须保持顺序、像素及帧数；不要求线程池固定使用某个线程 ID。
        var received = new List<int>();
        var ordered = new ResultFrameWriter(frame =>
        {
            if (frame.Image.Pixels[0] != (byte)(frame.BatchIndex % 256))
                throw new InvalidOperationException("队列中的像素发生了复用覆盖。");
            received.Add(frame.BatchIndex);
        });
        for (int i = 0; i < 257; i++)
            await ordered.EnqueueAsync(Frame(i), CancellationToken.None);
        await ordered.CompleteAsync().WaitAsync(timeout);
        Check(received.SequenceEqual(Enumerable.Range(0, 257)), "缓存写入不能乱序、重复或丢帧。");
        Check(ordered.WrittenFrames == 257, "只统计实际写完的帧。");

        // 精确控制消费者，使容量为 1 的队列已满；第三帧必须等待，取消只能撤销这次等待。
        using (var release = new ManualResetEventSlim())
        using (var stop = new CancellationTokenSource())
        {
            var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var saved = new List<int>();
            var bounded = new ResultFrameWriter(frame =>
            {
                entered.TrySetResult();
                if (!release.Wait(timeout))
                    throw new TimeoutException("未释放受控编码器。");
                saved.Add(frame.BatchIndex);
            }, capacity: 1);
            try
            {
                await bounded.EnqueueAsync(Frame(0), CancellationToken.None);
                await entered.Task.WaitAsync(timeout);
                await bounded.EnqueueAsync(Frame(1), CancellationToken.None);
                var blocked = bounded.EnqueueAsync(Frame(2), stop.Token).AsTask();
                Check(!blocked.IsCompleted, "满队列必须阻塞生产者，不能丢弃帧或无限扩张。");
                Check(bounded.WrittenFrames == 0, "已入队但未写完的帧不得计入 FPS。");
                stop.Cancel();
                await RejectAsync<OperationCanceledException>(blocked);
                var finishing = bounded.CompleteAsync();
                Check(!finishing.IsCompleted, "停止后仍必须等待已接收帧写完。");
                release.Set();
                await finishing.WaitAsync(timeout);
                Check(saved.SequenceEqual([0, 1]) && bounded.WrittenFrames == 2,
                    "取消不得丢掉已接收帧，也不得保存未入队的第三帧。");
            }
            finally
            {
                release.Set();
                await bounded.CompleteAsync().WaitAsync(timeout);
            }
        }

        // 模拟编码/磁盘异常：满队列的生产者必须及时醒来并获得原始错误，不能死锁或伪装成功。
        using (var fail = new ManualResetEventSlim())
        {
            var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int attempts = 0;
            var broken = new ResultFrameWriter(_ =>
            {
                Interlocked.Increment(ref attempts);
                entered.TrySetResult();
                if (!fail.Wait(timeout))
                    throw new TimeoutException("未触发受控写入故障。");
                throw new IOException("synthetic encoder failure");
            }, capacity: 1);
            try
            {
                await broken.EnqueueAsync(Frame(0), CancellationToken.None);
                await entered.Task.WaitAsync(timeout);
                await broken.EnqueueAsync(Frame(1), CancellationToken.None);
                var blocked = broken.EnqueueAsync(Frame(2), CancellationToken.None).AsTask();
                Check(!blocked.IsCompleted, "错误回归必须确实覆盖等待中的生产者。");
                fail.Set();
                await RejectAsync<IOException>(blocked);
                await RejectAsync<IOException>(broken.CompleteAsync());
                await RejectAsync<IOException>(broken.EnqueueAsync(Frame(3), CancellationToken.None).AsTask());
                Check(broken.WrittenFrames == 0 && attempts == 1, "写入失败后不可继续编码队列余帧。");
            }
            finally
            {
                fail.Set();
                try
                { await broken.CompleteAsync().WaitAsync(timeout); }
                catch (IOException) { }
            }
        }

        var empty = new ResultFrameWriter(_ => throw new InvalidOperationException("空队列不可写入。"));
        await empty.CompleteAsync().WaitAsync(timeout);
        Check(empty.WrittenFrames == 0, "未处理帧就停止时应正常收尾。");

        // 队列落后时允许累计数不增长；Finish 的排空/封装时间必须真实降低最终 FPS。
        var meter = new VideoFrameRateMeter();
        meter.UpdateCompleted(0, 0.1);
        meter.UpdateCompleted(4, 0.5);
        meter.UpdateCompleted(4, 1.0);
        Check(meter.FramesPerSecond == 0 && meter.AverageFramesPerSecond == 4,
            "没有已完成帧的窗口不能显示入队吞吐率。");
        meter.UpdateCompleted(8, 1.2);
        meter.Finish(2.0);
        Check(meter.Frames == 8 && meter.AverageFramesPerSecond == 4 && meter.FramesPerSecond == 4,
            "最终 FPS 必须包含消费者排空和封装时间。");
        await RejectAsync<ArgumentOutOfRangeException>(Task.Run(() => meter.UpdateCompleted(7, 2.1)));
        await RejectAsync<ArgumentOutOfRangeException>(Task.Run(() => meter.Finish(double.NaN)));

        string output = Environment.GetEnvironmentVariable("VISION_TEST_OUTPUT")
            ?? Path.Combine(root, "artifacts", "video-cache-20261014");
        Directory.CreateDirectory(output);
        File.WriteAllText(
            Path.Combine(output, "queue-checks.json"),
            JsonSerializer.Serialize(new { passed = true, checks }));
        Console.WriteLine($"Video cache concurrency/FPS checks passed: {checks}");
    }
}
