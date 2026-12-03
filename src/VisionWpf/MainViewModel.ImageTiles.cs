using System.Globalization;
using System.Windows;
using System.Windows.Input;
using OpenCvSharp;
using VisionSdk;

namespace VisionWpf;

public sealed partial class MainViewModel
{
    private string? currentImagePath;
    private bool enableImageTiles;
    private bool includeFullImage;

    public bool SupportsImageTiles => model?.Contract.Task is "detect" or "obb" or "segment" or "pose";
    public bool CanConfigureImageTiles => CanChange && SupportsImageTiles;
    public bool CanEditImageTileSizes => CanConfigureImageTiles && EnableImageTiles;

    public bool EnableImageTiles
    {
        get => enableImageTiles;
        set
        {
            if (!CanConfigureImageTiles || value == enableImageTiles)
                return;
            enableImageTiles = value;
            Changed();
            Changed(nameof(CanEditImageTileSizes));
        }
    }

    public bool IncludeFullImage
    {
        get => includeFullImage;
        set
        {
            if (!CanEditImageTileSizes || value == includeFullImage)
                return;
            includeFullImage = value;
            Changed();
        }
    }

    public string TileWidth { get; set; } = "640";
    public string TileHeight { get; set; } = "640";
    public string TileOverlapX { get; set; } = "128";
    public string TileOverlapY { get; set; } = "128";
    public ICommand RetryImageCommand { get; }

    private void SetTileDefaults(ModelContract contract)
    {
        TileWidth = contract.Width.ToString(CultureInfo.InvariantCulture);
        TileHeight = contract.Height.ToString(CultureInfo.InvariantCulture);
        TileOverlapX = (contract.Width / 5).ToString(CultureInfo.InvariantCulture);
        TileOverlapY = (contract.Height / 5).ToString(CultureInfo.InvariantCulture);
        Changed(nameof(TileWidth));
        Changed(nameof(TileHeight));
        Changed(nameof(TileOverlapX));
        Changed(nameof(TileOverlapY));
        Changed(nameof(SupportsImageTiles));
        Changed(nameof(CanConfigureImageTiles));
        Changed(nameof(CanEditImageTileSizes));
    }

    private ImageTileOptions? SnapshotImageTileSettings()
    {
        if (!SupportsImageTiles || !EnableImageTiles)
            return null;
        if (!int.TryParse(TileWidth, out int w) || w <= 0 || w > 16384 ||
            !int.TryParse(TileHeight, out int h) || h <= 0 || h > 16384)
            throw new ArgumentException("切片宽、高须为 1 到 16,384 之间的整数。");
        if (!int.TryParse(TileOverlapX, out int x) || x < 0 || x >= w ||
            !int.TryParse(TileOverlapY, out int y) || y < 0 || y >= h)
            throw new ArgumentException("水平和垂直重叠须为非负整数，并小于对应的切片尺寸。");
        return new(w, h, x, y, IncludeFullImage);
    }

    private async Task PresentTiledImageAsync(Mat image, VisionModel current, InferenceOptions options,
        CancellationToken token, string path, bool retainResults, ImageTileOptions tiles, int batchSize)
    {
        var dispatcher = Application.Current.Dispatcher;
        var (prediction, summary) = ImageTileInference.Run(image, current, options, tiles, batchSize, token,
            progress => dispatcher.Invoke(() => Status = progress));
        token.ThrowIfCancellationRequested();
        BeginResult(path, false, current, options, retainResults, tiles: summary);
        try
        {
            await PresentResultAsync(image, current, prediction, token, summary.TileBatchSize, summary.TileCount, 0,
                tiles: summary);
        }
        catch
        {
            resultSession?.Dispose();
            resultSession = null;
            throw;
        }
    }
}
