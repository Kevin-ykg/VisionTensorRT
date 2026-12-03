namespace VisionWpf;

internal sealed record ImageTileOptions(int Width, int Height, int OverlapX, int OverlapY, bool IncludeFullImage);

public sealed record ImageTileSummary(
    int Width, int Height, int OverlapX, int OverlapY, int Columns, int Rows, int TileCount,
    bool EndOverlapIncreases, bool IncludedFullImage, int RequestedBatchSize, int TileBatchSize, int BatchCount,
    int SubmittedImages, int PaddingImages, int InputsAtDetectionLimit, double MergeMs)
{
    public bool UsedOverview { get; init; }
    public int ReconciledLargeObjects { get; init; }
    public int AbsorbedFragments { get; init; }
    public int ReviewRegionCount { get; init; }
}

internal sealed class ImageTileGrid
{
    private readonly Axis columns;
    private readonly Axis rows;

    public ImageTileGrid(int width, int height, ImageTileOptions options)
    {
        if (width > 16384 || height > 16384 || (long)width * height * 3 > 256L * 1024 * 1024)
            throw new ArgumentException("原图超出容量：单边最多 16,384 像素，BGR 数据最多 256 MiB。");
        columns = new(width, options.Width, options.OverlapX);
        rows = new(height, options.Height, options.OverlapY);
        Count = checked(columns.Count * rows.Count);
    }

    public int Columns => columns.Count;
    public int Rows => rows.Count;
    public int Count { get; }
    public int InputWidth => columns.Size;
    public int InputHeight => rows.Size;
    public bool EndOverlapIncreases => columns.EndOverlapIncreases || rows.EndOverlapIncreases;

    public TileArea this[int index]
    {
        get
        {
            int x = columns.Start(index % Columns);
            int y = rows.Start(index / Columns);
            return new(x, y, Math.Min(columns.Size, columns.Length - x), Math.Min(rows.Size, rows.Length - y));
        }
    }

    private readonly record struct Axis(int Length, int TileSize, int Overlap)
    {
        public int Size => Math.Min(Length, TileSize);
        private int Step => TileSize - Overlap;
        public int Count => Length <= TileSize ? 1 : 1 + (Length - TileSize + Step - 1) / Step;
        public int Start(int index) => Overlap == 0 ? index * Step : Math.Min(index * Step, Length - Size);
        public bool EndOverlapIncreases => Count > 1 && Overlap > 0 && (Length - TileSize) % Step != 0;
    }
}

internal readonly record struct TileArea(int X, int Y, int Width, int Height)
{
    public int Right => X + Width;
    public int Bottom => Y + Height;
    public TileBounds Bounds => new(X, Y, Right, Bottom);
}

internal readonly record struct TileBounds(float Left, float Top, float Right, float Bottom)
{
    public float Width => Math.Max(0, Right - Left);
    public float Height => Math.Max(0, Bottom - Top);
    public double Area => (double)Width * Height;

    public TileBounds Intersect(TileBounds other) => new(
        Math.Max(Left, other.Left), Math.Max(Top, other.Top),
        Math.Min(Right, other.Right), Math.Min(Bottom, other.Bottom));

    public TileBounds Union(TileBounds other) => new(
        Math.Min(Left, other.Left), Math.Min(Top, other.Top),
        Math.Max(Right, other.Right), Math.Max(Bottom, other.Bottom));
}
