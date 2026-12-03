using System.Text.Json;
using OpenCvSharp;
using VisionSdk;
using VisionWpf;

/// <summary>直接编译生产视口/缓存实现，验证坐标不变、文件成对保存和停止/失败边界，无需 GPU。</summary>
internal static class ResultChecks
{
    /// <summary>验证视口坐标、JSON 格式、媒体缓存及成对导出回滚；使用临时结果，不需要真实模型。</summary>
    internal static void Run(string root)
    {
        int checks = 0;

        // 记录成功断言；失败时保留说明便于定位格式或边界问题。
        void Check(bool value, string message)
        {
            if (!value)
                throw new InvalidOperationException(message);
            checks++;
        }

        // 验证保存/缓存边界拒绝指定非法操作，意外成功同样使回归失败。
        void Reject<T>(Action work)
            where T : Exception
        {
            try
            {
                work();
            }
            catch (T)
            {
                checks++;
                return;
            }

            throw new InvalidOperationException("Expected " + typeof(T).Name);
        }

        var view = new ImageViewport();
        view.Resize(1000, 700);
        view.SetImage(800, 600);
        double imageX = (290 - view.Left) / view.Scale, imageY = (180 - view.Top) / view.Scale;
        view.ZoomAt(290, 180, 120);
        Check(
            Math.Abs((290 - view.Left) / view.Scale - imageX) < 1e-9 && Math.Abs((180 - view.Top) / view.Scale - imageY) < 1e-9,
            "滚轮锚点必须对应同一原图像素");
        view.ZoomAt(290, 180, -120);
        Check(Math.Abs(view.Zoom - 1) < 1e-9 && Math.Abs(view.PanX) < 1e-9, "滚轮反向应恢复视口");
        double left = view.Left, top = view.Top;
        view.DragBy(32, -21);
        Check(Math.Abs(view.Left - left - 32) < 1e-9 && Math.Abs(view.Top - top + 21) < 1e-9, "拖动位移错误");
        view.ZoomAt(290, 180, 240);
        double centerX = (500 - view.Left) / view.Scale;
        view.Resize(1400, 980);
        Check(Math.Abs((700 - view.Left) / view.Scale - centerX) < 1e-9, "窗口缩放应保持观察中心");
        double zoom = view.Zoom;
        view.SetImage(800, 600);
        Check(view.Zoom == zoom, "同尺寸视频下一帧不应复位");
        view.SetImage(0, 0);
        view.SetImage(800, 600);
        Check(view.Zoom == 1 && view.PanX == 0, "打开同尺寸新图片应复位");
        view.ZoomAt(700, 490, 120000);
        Check(view.Zoom == 32 && double.IsFinite(view.Left), "缩放上限错误");
        view.ZoomAt(700, 490, -120000);
        Check(view.Zoom == .1, "缩放下限错误");
        view.Reset();
        Check(view.Zoom == 1 && view.PanX == 0 && view.PanY == 0, "适应窗口按钮应复位");
        string output = Path.Combine(
            Environment.GetEnvironmentVariable("VISION_TEST_OUTPUT") ?? Path.Combine(root, "artifacts", "json-export-20261014"),
            "边界验证");
        Directory.CreateDirectory(output);
        string cache = Path.Combine(output, "cache");
        string source = Path.Combine(output, "输入.png");
        File.WriteAllText(source, "source must remain unchanged");
        var contract = ModelContract.Load(Path.Combine(root, "models", "yolo11n.fp32.json"));
        const int w = 65, h = 47, stride = 196;
        var pixels = new byte[h * stride];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int offset = y * stride + x * 3;
                pixels[offset] = (byte)(x * 3);
                pixels[offset + 1] = (byte)(y * 4);
                pixels[offset + 2] = 210;
            }

        var image = new BgrImage(pixels, w, h, stride);
        var prediction = new Prediction(
            [new VisionObject(
            0,
            "测试目标",
            .9f,
            20,
            30,
            11,
            22,
            .3f,
            [new Keypoint(12, 13, .8f)],
            new InstanceMask(3, 4, 2, 2, [0, 255, 255, 0]))],
            new Timing(1, 2, 3, 6, 7));
        string png = Path.Combine(output, "原尺寸标注.png");
        using (var session = new ResultSession(cache, source, false, contract, new()))
        {
            session.Append(image, prediction, 0, 4, 1);
            Reject<InvalidOperationException>(() => session.Export(png, true));
            session.Finish("completed");
            session.Export(png, true);
            using var decoded = Cv2.ImDecode(File.ReadAllBytes(png), ImreadModes.Color);
            Check(decoded.Width == w && decoded.Height == h, "PNG 应保留奇数原图尺寸");
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    var p = decoded.At<Vec3b>(y, x);
                    Check(
                        p.Item0 == pixels[y * stride + x * 3] && p.Item1 == pixels[y * stride + x * 3 + 1] && p.Item2 == 210,
                        "PNG 不得包含缩放、行填充或有损误差");
                }

            string jsonText = File.ReadAllText(png + ".json");
            using var doc = JsonDocument.Parse(jsonText);
            Check(
                doc.RootElement.GetProperty("schemaVersion")
                    .GetInt32() == 2 &&
                    !doc.RootElement.GetProperty("includesMasks")
                    .GetBoolean() &&
                    !doc.RootElement.TryGetProperty("maskEncoding", out _),
                "结果格式应明确省略掩膜");
            Check(
                jsonText.Contains("\n  \"schemaVersion\"") && jsonText.Contains("测试目标"),
                "JSON 应使用两空格缩进、换行和可读中文");
            var frame = doc.RootElement.GetProperty("frames")[0];
            Check(
                frame.GetProperty("submittedBatch")
                    .GetInt32() == 4 &&
                    doc.RootElement.GetProperty("processedFrames")
                    .GetInt32() == 1,
                "固定 batch 补图只导出一张真实图片");
            var item = frame.GetProperty("prediction").GetProperty("objects")[0];
            Check(!item.TryGetProperty("mask", out _) && !item.TryGetProperty("pixels", out _), "导出对象不应包含掩膜信息");
            Check(
                prediction.Objects[0].Mask!.Pixels.SequenceEqual(new byte[] { 0, 255, 255, 0 }),
                "JSON 导出不得修改用于 SDK/绘图的原始掩膜");
            Check(
                item.GetProperty("keypoints")[0].GetProperty("x")
                    .GetSingle() == 12 &&
                    item.GetProperty("label")
                    .GetString() == "测试目标",
                "结构化信息丢失");
            Reject<IOException>(() => session.Export(source, true));
            Reject<IOException>(() => session.Export(png, false));
            // 模拟第二个文件被占用：第一个媒体已替换，必须回滚成原有文件。
            File.WriteAllText(png, "old media");
            File.WriteAllText(png + ".json", "old json");
            using (var locked = new FileStream(png + ".json", FileMode.Open, FileAccess.Read, FileShare.Read))
                Reject<IOException>(() => session.Export(png, true));
            Check(
                File.ReadAllText(png) == "old media" && File.ReadAllText(png + ".json") == "old json",
                "失败后没有恢复原文件对");
            session.Export(png, true);
            Check(File.ReadAllBytes(png).SequenceEqual(File.ReadAllBytes(session.MediaPath)), "失败后应能重试保存");
        }

        foreach (string state in new[]
        {
            "completed",
            "stopped",
            "failed"
        })
        {
            string target = Path.Combine(output, state + ".mp4");
            using var session = new ResultSession(cache, source, true, contract, new(), 12.5);
            for (int i = 0; i < 5; i++)
                session.Append(image, prediction, i / 4, 4, i == 4 ? 1 : 4);
            session.Finish(state, state == "failed" ? "模拟推理失败" : null);
            session.Export(target, true);
            using var video = new VideoCapture(target);
            int count = 0;
            using var mat = new Mat();
            while (video.Read(mat) && !mat.Empty())
                count++;
            Check(count == 5 && video.FrameWidth == 66 && video.FrameHeight == 48, "视频应只补右下黑边且不丢帧");
            Check(Math.Abs(video.Fps - 12.5) < .001, "导出播放帧率应使用源 FPS");
            using var doc = JsonDocument.Parse(File.ReadAllText(target + ".json"));
            Check(doc.RootElement.GetProperty("completion").GetString() == state, "完成/停止/失败状态应可区分");
            var frames = doc.RootElement.GetProperty("frames");
            Check(
                frames.EnumerateArray()
                    .All(f => !f.GetProperty("prediction")
                    .GetProperty("objects")[0].TryGetProperty("mask", out _)),
                "视频逐帧 JSON 也应省略掩膜");
            Check(
                frames.GetArrayLength() == 5 &&
                    frames[4].GetProperty("timestampMs")
                    .GetDouble() == 320 &&
                    frames[4].GetProperty("width")
                    .GetInt32() == 65,
                "JSON 应保留原图坐标与对应帧时间");
        }

        using (var empty = new ResultSession(cache, source, true, contract, new(), double.NaN))
        {
            empty.Finish("stopped");
            Check(!empty.IsReady && empty.UsedFallbackFps && empty.PlaybackFps == 25, "空视频或非法 FPS 处理错误");
        }

        using (var failed = new ResultSession(cache, source, false, contract, new()))
        {
            failed.Append(image, prediction, 0, 1, 1);
            Reject<InvalidOperationException>(() => failed.Append(image, prediction, 1, 1, 1));
            failed.Finish("failed");
            Check(!failed.IsReady, "不完整写入的媒体/JSON 不能保存");
        }

        Check(Directory.GetFileSystemEntries(cache).Length == 0, "Dispose 应清理自身缓存");
        Check(!Directory.EnumerateFiles(output).Any(p => p.EndsWith(".tmp") || p.EndsWith(".bak")), "保存后残留临时文件");
        Check(File.ReadAllText(source) == "source must remain unchanged", "不可覆盖输入素材");
        File.WriteAllText(Path.Combine(output, "checks.json"), JsonSerializer.Serialize(new
        {
            passed = true,
            checks
        }));
        Console.WriteLine($"Viewport/media/JSON checks passed: {checks}");
    }
}
