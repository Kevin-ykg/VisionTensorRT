using System.Runtime.ExceptionServices;
using System.Threading.Channels;
using VisionSdk;

namespace VisionWpf;

/// <summary>拥有独立托管像素的待保存帧；不得传入随 Mat 释放而失效的指针。</summary>
internal sealed record ResultFrame(BgrImage Image, Prediction Prediction, int BatchIndex, int SubmittedBatch, int ValidImages);

/// <summary>
/// 一个生产者负责推理/绘图，一个消费者顺序编码。默认最多排队四帧；队列满时等待，绝不丢帧。
/// 写入完成后才增加计数，避免把“已入队”误算为“已保存”。不持有或调用 TensorRT 模型。
/// </summary>
internal sealed class ResultFrameWriter
{
    private readonly Channel<ResultFrame> channel;
    private readonly Task worker;
    private ExceptionDispatchInfo? failure;
    private long writtenFrames;

    public long WrittenFrames => Interlocked.Read(ref writtenFrames);

    /// <summary>append 仅在单个后台消费者中调用；调用者负责在 CompleteAsync 后关闭缓存会话。</summary>
    public ResultFrameWriter(Action<ResultFrame> append, int capacity = 4)
    {
        ArgumentNullException.ThrowIfNull(append);
        if (capacity < 1)
            throw new ArgumentOutOfRangeException(nameof(capacity));
        channel = Channel.CreateBounded<ResultFrame>(new BoundedChannelOptions(capacity)
        {
            SingleReader = true,
            SingleWriter = true,
            FullMode = BoundedChannelFullMode.Wait,
            AllowSynchronousContinuations = false
        });
        worker = Task.Run(async () =>
        {
            try
            {
                await foreach (var frame in channel.Reader.ReadAllAsync())
                {
                    append(frame);
                    Interlocked.Increment(ref writtenFrames);
                }
            }
            catch (Exception ex)
            {
                // 先发布原始编码/I/O 错误，再唤醒等待空位的生产者，避免只看到 ChannelClosedException。
                Volatile.Write(ref failure, ExceptionDispatchInfo.Capture(ex));
                channel.Writer.TryComplete(ex);
                throw;
            }
            finally
            {
                // 失败后释放尚未写出的像素引用；正常结束时队列已空。
                while (channel.Reader.TryRead(out _))
                { }
            }
        });
    }

    /// <summary>
    /// 入队前允许取消。成功入队后，调用者仍需交付该帧 UI；消费者不使用用户取消令牌，
    /// 因而停止处理不会丢掉已接收的帧。像素和 Prediction 在完成消费前不得被修改。
    /// </summary>
    public async ValueTask EnqueueAsync(ResultFrame frame, CancellationToken token)
    {
        Volatile.Read(ref failure)?.Throw();
        try
        {
            await channel.Writer.WriteAsync(frame, token);
        }
        catch (ChannelClosedException)
        {
            Volatile.Read(ref failure)?.Throw();
            throw;
        }
    }

    /// <summary>停止接收并等待全部已接收帧；正常结束、取消、推理失败和退出都必须等待它。</summary>
    public async Task CompleteAsync()
    {
        channel.Writer.TryComplete();
        await worker;
    }
}
