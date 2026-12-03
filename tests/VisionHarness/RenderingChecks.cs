using System.Runtime.InteropServices;
using System.Text.Json;
using OpenCvSharp;
using VisionSdk;

/// <summary>验证新增绘图 API 的所有权、stride、错误恢复和任务专用输出。</summary>
// 对比原图尺寸像素和 SDK 对象，不将 WPF 屏幕缩放误当算法坐标变化。
internal static class RenderingChecks
{
    /// <summary>用真实任务结果验证原图不变、旧结果重绘、stride、中文标签和并发串行化。</summary>
    internal static void Run(VisionModel model, Mat source, Prediction prediction, InferenceOptions options, string output)
    {
        int stride = checked((int)source.Step());
        var pixels = new byte[checked((source.Height - 1) * stride + source.Width * 3)];
        Marshal.Copy(source.Data, pixels, 0, pixels.Length);
        var original = pixels.ToArray();
        string savedResult = JsonSerializer.Serialize(prediction.Objects);
        var first = model.GenerateImage(pixels, source.Width, source.Height, stride, prediction);
        Require(pixels.SequenceEqual(original), "GenerateImage mutated its source");
        // 再推理后重绘旧 Prediction，验证无悬空指针、结果不会借用下一帧存储。
        model.Detect(pixels, source.Width, source.Height, stride, options);
        var repeated = model.GenerateImage(pixels, source.Width, source.Height, stride, prediction);
        Require(first.Pixels.SequenceEqual(repeated.Pixels), "Old Prediction changed after Detect");
        Require(savedResult == JsonSerializer.Serialize(prediction.Objects), "Result mutated during rendering");
        Require(first.Stride % 4 == 0, "Output stride is not aligned");
        // 空结果必须是逐像素原图副本，输入有额外行填充，输出填充字节应为零。
        const int width = 7, height = 9, paddedStride = 26;
        var padded = Enumerable.Range(0, paddedStride * height).Select(i => (byte)(i % 251)).ToArray();
        var empty = new Prediction([], new(0, 0, 0, 0, 0));
        var emptyImage = model.GenerateImage(padded, width, height, paddedStride, empty);
        for (int y = 0; y < height; ++y)
        {
            Require(
                padded.AsSpan(y * paddedStride, width * 3)
                    .SequenceEqual(emptyImage.Pixels.AsSpan(y * emptyImage.Stride, width * 3)),
                "Padded input changed");
            Require(
                emptyImage.Pixels.AsSpan(y * emptyImage.Stride + width * 3, emptyImage.Stride - width * 3)
                    .IndexOfAnyExcept((byte)0) == -1,
                "Nonzero output padding");
        }

        Expect<ArgumentException>(() => model.GenerateImage(new byte[3], 7, 9, 21, empty));
        Expect<InvalidOperationException>(
            () => model.GenerateImage(padded, width, height, paddedStride, empty, new RenderOptions(MaskOpacity: float.NaN)));
        var invalid = new Prediction(
            [new(0, "test", 1, 4, 4, 4, 4, 0, [], new InstanceMask(6, 8, 2, 2, [255, 255, 255, 255]))],
            empty.Timing);
        Expect<InvalidOperationException>(() => model.GenerateImage(padded, width, height, paddedStride, invalid));
        // 检查任务绘图确实改变图像；逐行比较，不能把对齐填充误当作标注。
        if (prediction.Objects.Count > 0)
        {
            bool changed = false;
            for (int y = 0; y < source.Height; ++y)
                changed |= !original.AsSpan(y * stride, source.Width * 3)
                    .SequenceEqual(first.Pixels.AsSpan(y * first.Stride, source.Width * 3));
            Require(changed, "Nonempty task produced no visible overlay");
            // UTF-16 类别名的绘图不经过 OpenCV PutText，覆盖中文路径和文字。
            int classId = prediction.Objects[0].ClassId;
            string label = model.Contract.Labels[classId];
            try
            {
                model.Contract.Labels[classId] = "测试类别：行人";
                var unicode = model.GenerateImage(pixels, source.Width, source.Height, stride, prediction);
                Require(!unicode.Pixels.SequenceEqual(first.Pixels), "Unicode label was ignored");
                using var mat = new Mat(unicode.Height, unicode.Width, MatType.CV_8UC3, unicode.Pixels, unicode.Stride);
                Cv2.ImEncode(".png", mat, out var png);
                File.WriteAllBytes(Path.Combine(output, "中文标注.png"), png);
            }
            finally
            {
                model.Contract.Labels[classId] = label;
            }
        }

        Parallel.For(0, 4, i =>
        {
            if (i % 2 == 0)
                model.Detect(pixels, source.Width, source.Height, stride, options);
            else
                Require(
                    model.GenerateImage(pixels, source.Width, source.Height, stride, prediction)
                        .Pixels.SequenceEqual(first.Pixels),
                    "Concurrent render mismatch");
        });
        File.WriteAllText(
            Path.Combine(output, "render-checks.json"),
            JsonSerializer.Serialize(
            new
            {
                passed = true,
                checks = new[] {
            "input-unchanged",
            "old-result-redraw",
            "result-unchanged",
            "padded-stride",
            "empty-result",
            "bad-buffer",
            "NaN-options",
            "mask-bounds",
            "unicode",
            "concurrency"
        }
            },
            ModelContract.JsonOptions));
    }

    /// <summary>绘图回归的立即失败断言；避免继续使用已经不可信的结果。</summary>
    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }

    /// <summary>负例应抛出指定异常；若调用意外成功则明确报告失败。</summary>
    private static void Expect<T>(Action action)
        where T : Exception
    {
        try
        {
            action();
        }
        catch (T)
        {
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(T).Name}");
    }
}
