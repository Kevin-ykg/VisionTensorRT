using System.Diagnostics;
using OpenCvSharp;
using VisionSdk;

namespace VisionWpf;

internal static class ImageTileInference
{
    private const long BatchByteLimit = 512L * 1024 * 1024;

    public static (Prediction Prediction, ImageTileSummary Summary) Run(
        Mat image, VisionModel model, InferenceOptions inference, ImageTileOptions settings, int requestedBatch,
        CancellationToken token, Action<string> progress)
    {
        var grid = new ImageTileGrid(image.Width, image.Height, settings);
        var full = new TileArea(0, 0, image.Width, image.Height);
        var profile = model.Batch;
        bool supplement = grid.Count > 1 && settings.IncludeFullImage;
        int batchSize = grid.Count == 1 ? profile.Min : Math.Min(requestedBatch,
            (int)(BatchByteLimit / ((long)grid.InputWidth * grid.InputHeight * 3)));
        if (grid.Count == 1 && (long)image.Width * image.Height * 3 * profile.Min > BatchByteLimit)
            throw new ArgumentException($"整张图片在最小 Batch {profile.Min} 下超过 512 MiB，请用更小的切片分批处理。");
        if (batchSize < profile.Min)
            throw new ArgumentException($"切片尺寸与模型最小 Batch {profile.Min} 合计超过 512 MiB，请减小切片宽高。");
        if (supplement && (long)image.Width * image.Height * 3 * profile.Min > BatchByteLimit)
            throw new ArgumentException($"整图补检在最小 Batch {profile.Min} 下超过 512 MiB，请关闭整图补检。");

        int batches = (grid.Count - 1) / batchSize + 1 + (supplement ? 1 : 0);
        string detail = $"{image.Width}×{image.Height} · {grid.Columns}×{grid.Rows} · {grid.Count} 片 · {batches} 批";
        if (grid.EndOverlapIncreases)
            detail += " · 末端重叠增大";
        progress(detail + " · 0 片完成");

        var merger = new ImageTileMerger(image.Width, image.Height, model.Contract.Task, token);
        var timer = Stopwatch.StartNew();
        double preprocess = 0, inferenceMs = 0, postprocess = 0, native = 0, sdk = 0;
        int padding = 0, submitted = 0, atLimit = 0, calls = 0;
        Prediction? single = null;
        IReadOnlyList<VisionObject>? fullObjects = null;
        for (int first = 0; first < grid.Count;)
        {
            int count = Math.Min(batchSize, grid.Count - first);
            RunBatch(first, count, fullImage: grid.Count == 1);
            first += count;
            if (first == count || first == grid.Count || timer.ElapsedMilliseconds >= 120)
            {
                progress($"{detail} · {first}/{grid.Count} 片完成");
                timer.Restart();
            }
        }
        if (supplement)
        {
            progress(detail + " · 整图补检");
            RunBatch(grid.Count, 1, fullImage: true);
        }

        token.ThrowIfCancellationRequested();
        bool useOverview = !supplement && grid.Count > 1 &&
            model.Contract.Task == "detect" && merger.HasLargeFragments(grid.InputWidth, grid.InputHeight);
        if (useOverview)
        {
            progress(detail + " · 校准跨片大目标");
            fullObjects = RunReferenceBatch([full], InterpolationFlags.Linear)[0];
        }

        int reviewCount = 0;
        double reviewPreparationMs = 0;
        if (model.Contract.Task == "detect" && fullObjects is not null)
        {
            var reviewTimer = Stopwatch.StartNew();
            var regions = merger.FindReviewAreas(fullObjects, grid.InputWidth, grid.InputHeight);
            reviewCount = regions.Count;
            reviewPreparationMs += reviewTimer.Elapsed.TotalMilliseconds;
            if (reviewCount != 0)
            {
                progress(detail + $" · 复检 {reviewCount} 个跨片区域");
                var reviewed = new List<VisionObject>();
                foreach (var group in regions.Chunk(batchSize))
                {
                    var results = RunReferenceBatch(group, InterpolationFlags.Area);
                    for (int i = 0; i < group.Length; i++)
                        foreach (var item in results[i])
                            if (merger.ReviewObservation(item, group[i]) is { } observation)
                                reviewed.Add(observation);
                }
                reviewTimer.Restart();
                fullObjects = merger.RefineReferences(fullObjects, reviewed, grid.InputWidth, grid.InputHeight);
                reviewPreparationMs += reviewTimer.Elapsed.TotalMilliseconds;
            }
        }

        progress(detail + " · 合并结果");
        var mergeTimer = Stopwatch.StartNew();
        (int objects, int fragments) = (0, 0);
        if (fullObjects is not null)
        {
            if (model.Contract.Task == "detect")
                (objects, fragments) = merger.ReconcileLargeObjects(fullObjects, grid.InputWidth, grid.InputHeight, !supplement);
            if (supplement)
                foreach (var item in fullObjects)
                    merger.Add(grid.Count, full, item);
        }
        var prediction = new Prediction(single?.Objects ?? merger.Merge(),
            new Timing(preprocess, inferenceMs, postprocess, native, sdk));
        token.ThrowIfCancellationRequested();
        return (prediction, new ImageTileSummary(settings.Width, settings.Height, settings.OverlapX, settings.OverlapY,
            grid.Columns, grid.Rows, grid.Count, grid.EndOverlapIncreases, supplement, requestedBatch, batchSize, calls, submitted, padding,
            atLimit, grid.Count == 1 ? 0 : reviewPreparationMs + mergeTimer.Elapsed.TotalMilliseconds)
        {
            UsedOverview = useOverview,
            ReconciledLargeObjects = objects,
            AbsorbedFragments = fragments,
            ReviewRegionCount = reviewCount
        });

        IReadOnlyList<VisionObject>[] RunReferenceBatch(TileArea[] areas, InterpolationFlags interpolation)
        {
            token.ThrowIfCancellationRequested();
            var shape = model.Contract;
            var buffers = new List<Mat>();
            var views = new BgrImageView[Math.Max(profile.Min, areas.Length)];
            try
            {
                for (int i = 0; i < areas.Length; i++)
                {
                    token.ThrowIfCancellationRequested();
                    var area = areas[i];
                    var roi = new Mat(image, new Rect(area.X, area.Y, area.Width, area.Height));
                    buffers.Add(roi);
                    Mat input = roi;
                    double scale = Math.Min((double)shape.Width / area.Width, (double)shape.Height / area.Height);
                    if (scale < 1)
                    {
                        input = new Mat();
                        buffers.Add(input);
                        Cv2.Resize(roi, input, new Size(Math.Max(1, (int)Math.Round(area.Width * scale)),
                            Math.Max(1, (int)Math.Round(area.Height * scale))), interpolation: interpolation);
                    }
                    views[i] = new(input.Data, input.Width, input.Height, checked((int)input.Step()));
                }
                for (int i = areas.Length; i < views.Length; i++)
                    views[i] = views[areas.Length - 1];

                var batch = Submit(views, areas.Length);
                var result = new IReadOnlyList<VisionObject>[areas.Length];
                for (int i = 0; i < areas.Length; i++)
                {
                    CountIfAtLimit(batch.Results[i]);
                    float sx = (float)areas[i].Width / views[i].Width, sy = (float)areas[i].Height / views[i].Height;
                    result[i] = batch.Results[i].Objects.Select(item => item with
                    {
                        CenterX = item.CenterX * sx, CenterY = item.CenterY * sy, Width = item.Width * sx, Height = item.Height * sy
                    }).ToArray();
                }
                return result;
            }
            finally
            {
                for (int i = buffers.Count - 1; i >= 0; i--)
                    buffers[i].Dispose();
            }
        }

        BatchPrediction Submit(BgrImageView[] views, int count)
        {
            token.ThrowIfCancellationRequested();
            var batch = model.DetectBatch(views, inference);
            token.ThrowIfCancellationRequested();
            calls++;
            padding += views.Length - count;
            submitted += views.Length;
            preprocess += batch.Timing.PreprocessMs;
            inferenceMs += batch.Timing.InferenceMs;
            postprocess += batch.Timing.PostprocessMs;
            native += batch.Timing.NativeTotalMs;
            sdk += batch.Timing.SdkTotalMs;
            return batch;
        }

        void CountIfAtLimit(Prediction prediction)
        {
            if (prediction.Objects.Count == inference.MaxDetections)
                atLimit++;
        }

        void RunBatch(int first, int count, bool fullImage)
        {
            token.ThrowIfCancellationRequested();
            var areas = new TileArea[count];
            var views = new BgrImageView[Math.Max(count, profile.Min)];
            var buffers = new List<Mat>();
            try
            {
                for (int i = 0; i < count; i++)
                {
                    token.ThrowIfCancellationRequested();
                    var area = areas[i] = fullImage ? full : grid[first + i];
                    var roi = new Mat(image, new Rect(area.X, area.Y, area.Width, area.Height));
                    buffers.Add(roi);
                    Mat input = roi;
                    if (!fullImage && (area.Width < grid.InputWidth || area.Height < grid.InputHeight))
                    {
                        input = new Mat();
                        buffers.Add(input);
                        Cv2.CopyMakeBorder(roi, input, 0, grid.InputHeight - area.Height, 0, grid.InputWidth - area.Width,
                            BorderTypes.Constant | BorderTypes.Isolated, Scalar.All(114));
                    }
                    views[i] = new(input.Data, input.Width, input.Height, checked((int)input.Step()));
                }
                for (int i = count; i < views.Length; i++)
                    views[i] = views[count - 1];

                var batch = Submit(views, count);
                for (int i = 0; i < count; i++)
                {
                    var result = batch.Results[i];
                    CountIfAtLimit(result);
                    if (grid.Count == 1)
                    {
                        single = result;
                        continue;
                    }
                    if (fullImage)
                    {
                        fullObjects = result.Objects;
                        continue;
                    }
                    bool padded = areas[i].Width != views[i].Width || areas[i].Height != views[i].Height;
                    foreach (var item in result.Objects)
                    {
                        token.ThrowIfCancellationRequested();
                        merger.Add(first + i, areas[i], item, padded);
                    }
                }
            }
            finally
            {
                for (int i = buffers.Count - 1; i >= 0; i--)
                    buffers[i].Dispose();
                GC.KeepAlive(image);
            }
        }
    }
}
