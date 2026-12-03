using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;

namespace VisionWpf;

public partial class App
{
    /// <summary>实际 WPF 调度、模型、取消、重跑和导出回归。前后模式共用已加载的模型。</summary>
    private async Task RunImageTileChecksAsync(string[] args)
    {
        ShutdownMode = ShutdownMode.OnExplicitShutdown;
        var window = new MainWindow();
        MainWindow = window;
        var vm = (MainViewModel)window.DataContext;
        int exitCode = 0;
        try
        {
            vm.EnableLowLatency = false;
            vm.EnableResultSaving = false;
            await vm.LoadImageTestModelAsync(args[1]);
            vm.SelectedBatchSize = int.Parse(args[4]);
            int repetitions = int.Parse(args[9]);
            using var process = Process.GetCurrentProcess();
            var baseline = new List<double>();
            var sliced = new List<double>();

            await vm.OpenImageForTestAsync(args[2]);
            RequireFrame();
            for (int i = 0; i < repetitions; i++)
            {
                await vm.RetryImageForTestAsync();
                RequireFrame();
                baseline.Add(vm.ImageResponseMs);
            }
            vm.EnableResultSaving = true;
            await vm.RetryImageForTestAsync();
            await vm.ExportResultAsync(args[3] + "-whole.png", overwrite: true);
            vm.EnableResultSaving = false;
            vm.EnableImageTiles = true;
            vm.TileWidth = args[5];
            vm.TileHeight = args[6];
            vm.TileOverlapX = args[7];
            vm.TileOverlapY = args[8];
            bool stopIssued = false;
            vm.PropertyChanged += StopAtFirstProgress;
            await vm.RetryImageForTestAsync();
            vm.PropertyChanged -= StopAtFirstProgress;
            if (!stopIssued || vm.Frame is not null || vm.CanSave)
                throw new InvalidOperationException("停止后不应保留部分切片结果。");
            await vm.RetryImageForTestAsync();
            RequireFrame();
            for (int i = 0; i < repetitions; i++)
            {
                await vm.RetryImageForTestAsync();
                RequireFrame();
                sliced.Add(vm.ImageResponseMs);
            }

            vm.EnableResultSaving = true;
            await vm.RetryImageForTestAsync();
            RequireFrame();
            var tiles = vm.Frame!.Tiles ?? throw new InvalidOperationException("缺少切片摘要。");
            double savedPreviewMs = vm.ImageResponseMs;
            var exportTimer = Stopwatch.StartNew();
            await vm.ExportResultAsync(args[3] + "-tiles.png", overwrite: true);
            double exportMs = exportTimer.Elapsed.TotalMilliseconds;
            SavePreview(window, args[3] + "-window.png");
            vm.IncludeFullImage = true;
            await vm.RetryImageForTestAsync();
            RequireFrame();
            var supplement = vm.Frame!.Tiles!;
            if (supplement.IncludedFullImage != (tiles.TileCount > 1) ||
                WithoutReviews(supplement) != WithoutReviews(tiles) + (tiles.TileCount > 1 && !tiles.UsedOverview ? 1 : 0))
                throw new InvalidOperationException("整图补检批次数与切片数量不符。");

            static int WithoutReviews(ImageTileSummary value) =>
                value.BatchCount - (value.ReviewRegionCount + value.TileBatchSize - 1) / value.TileBatchSize;

            var dense = vm.RenderDenseImageForTest();
            int lastObjectPixel = 95 * dense.Stride + 80 * 3;
            if (!dense.Pixels.AsSpan(lastObjectPixel, 3).ContainsAnyExcept((byte)0))
                throw new InvalidOperationException("第 1001 项没有绘制到画布。");

            process.Refresh();
            File.WriteAllText(args[3] + ".json", JsonSerializer.Serialize(new
            {
                BaselineMs = baseline,
                SlicedMs = sliced,
                SavedPreviewMs = savedPreviewMs,
                ExportMs = exportMs,
                PeakWorkingSetBytes = process.PeakWorkingSet64,
                Tiles = tiles,
                Supplement = supplement,
                DenseObjectsRendered = 1001,
                StopAndRetry = stopIssued
            }, ResultSession.JsonOptions));

            void RequireFrame()
            {
                if (vm.Frame is null)
                    throw new InvalidOperationException(vm.Status);
            }

            void StopAtFirstProgress(object? sender, System.ComponentModel.PropertyChangedEventArgs e)
            {
                if (e.PropertyName == nameof(vm.Status) && vm.Status.Contains('/') &&
                    vm.Status.EndsWith("片完成", StringComparison.Ordinal) &&
                    vm.StopCommand.CanExecute(null))
                {
                    stopIssued = true;
                    vm.StopCommand.Execute(null);
                }
            }
        }
        catch (Exception ex)
        {
            exitCode = 1;
            File.WriteAllText(args[3] + ".error.txt", ex.ToString());
        }
        finally
        {
            await vm.ShutdownAsync();
            Shutdown(exitCode);
        }
    }
}
