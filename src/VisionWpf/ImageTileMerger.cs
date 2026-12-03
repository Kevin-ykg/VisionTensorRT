using OpenCvSharp;
using VisionSdk;

namespace VisionWpf;

/// <summary>候选的几何和实例数据均使用原图坐标，切片边界仅用于判断观测是否截断。</summary>
internal sealed partial class ImageTileMerger(int width, int height, string task, CancellationToken token)
{
    private const float EdgeTolerance = 2;
    private readonly List<Candidate> candidates = [];
    private readonly bool rotated = task == "obb";
    private int nextId;

    [Flags]
    private enum Edge { None = 0, Left = 1, Top = 2, Right = 4, Bottom = 8 }

    private sealed record Candidate(int Id, int Source, TileArea Tile, VisionObject Object,
        TileBounds Bounds, Point2f[]? Polygon, double Area, Edge Cut);

    public void Add(int source, TileArea tile, VisionObject item, bool padded = false)
    {
        if (item.Width <= 0 || item.Height <= 0 ||
            (padded && (item.CenterX < 0 || item.CenterX >= tile.Width || item.CenterY < 0 || item.CenterY >= tile.Height)))
            return;

        var global = item with
        {
            CenterX = item.CenterX + tile.X,
            CenterY = item.CenterY + tile.Y,
            Keypoints = item.Keypoints.Select(point => point with
            {
                X = Math.Clamp(point.X, 0, tile.Width) + tile.X,
                Y = Math.Clamp(point.Y, 0, tile.Height) + tile.Y,
                Confidence = padded && (point.X < 0 || point.X >= tile.Width || point.Y < 0 || point.Y >= tile.Height)
                    ? 0 : point.Confidence
            }).ToArray(),
            Mask = TranslateMask(item.Mask, tile)
        };

        var rawBox = new TileBounds(global.CenterX - global.Width / 2, global.CenterY - global.Height / 2,
            global.CenterX + global.Width / 2, global.CenterY + global.Height / 2);
        Point2f[]? polygon = null;
        var bounds = rawBox.Intersect(tile.Bounds);
        double area = bounds.Area;
        if (rotated)
        {
            var corners = new RotatedRect(new Point2f(global.CenterX, global.CenterY),
                new Size2f(global.Width, global.Height), global.Angle * 180 / MathF.PI).Points();
            area = Cv2.IntersectConvexConvex(corners, Rectangle(tile.Bounds), out polygon);
            if (area <= 0 || polygon.Length < 3)
                return;
            bounds = new(polygon.Min(p => p.X), polygon.Min(p => p.Y), polygon.Max(p => p.X), polygon.Max(p => p.Y));
        }
        else
            global = WithBox(global, bounds);
        if (area <= 0)
            return;

        var cut = Edge.None;
        float toleranceX = CutTolerance(tile.Width), toleranceY = CutTolerance(tile.Height);
        if (tile.X > 0 && bounds.Left <= tile.X + toleranceX) cut |= Edge.Left;
        if (tile.Y > 0 && bounds.Top <= tile.Y + toleranceY) cut |= Edge.Top;
        if (tile.Right < width && bounds.Right >= tile.Right - toleranceX) cut |= Edge.Right;
        if (tile.Bottom < height && bounds.Bottom >= tile.Bottom - toleranceY) cut |= Edge.Bottom;
        candidates.Add(new(nextId++, source, tile, global, bounds, polygon, area, cut));
    }

    private static float CutTolerance(int length) => Math.Clamp(length * .015f, EdgeTolerance, 12f);

    public bool HasLargeFragments(int tileWidth, int tileHeight) =>
        candidates.Where(c => c.Cut != Edge.None &&
            (c.Bounds.Width >= tileWidth * .45 || c.Bounds.Height >= tileHeight * .45))
            .GroupBy(c => c.Object.ClassId).Any(group => group.Select(c => c.Source).Distinct().Skip(1).Any());

    /// <summary>用高置信度整图形状归并长距离残片。完整的独立小框需要额外的投影一致性。</summary>
    public (int Objects, int Fragments) ReconcileLargeObjects(IReadOnlyList<VisionObject> overview, int tileWidth,
        int tileHeight, bool addReference = true)
    {
        var full = new TileArea(0, 0, width, height);
        var references = overview.Select(obj => (Object: obj, Bounds: BoxOf(obj))).ToArray();
        var anchors = references.Where(reference => reference.Object.Confidence >= .7f &&
            IsLarge(reference.Bounds, tileWidth, tileHeight)).ToArray();
        if (anchors.Length == 0)
            return default;
        var tiledByClass = candidates.ToLookup(c => c.Object.ClassId);
        var matches = new Dictionary<int, List<int>>();
        for (int index = 0; index < anchors.Length; index++)
        {
            token.ThrowIfCancellationRequested();
            var anchor = anchors[index];
            foreach (var candidate in tiledByClass[anchor.Object.ClassId])
            {
                if (!FitsLargeObject(candidate, anchor.Bounds))
                    continue;
                // 若同类整图预测还能更好地解释这个局部，留给独立实例的跨片处理。
                if (references.Any(other => !ReferenceEquals(other.Object, anchor.Object) &&
                    other.Object.ClassId == anchor.Object.ClassId && other.Object.Confidence >= .45f &&
                    other.Bounds.Area < anchor.Bounds.Area * .65 &&
                    Ratio(other.Bounds.Intersect(candidate.Bounds).Area, other.Bounds.Area + candidate.Area -
                        other.Bounds.Intersect(candidate.Bounds).Area) >= .40))
                    continue;
                if (!matches.TryGetValue(candidate.Id, out var indices))
                    matches.Add(candidate.Id, indices = []);
                indices.Add(index);
            }
        }
        var unique = candidates.Where(c => matches.TryGetValue(c.Id, out var indices) && indices.Count == 1)
            .ToLookup(c => matches[c.Id][0]);
        var absorbed = new HashSet<int>();
        int reconciled = 0;
        for (int index = 0; index < anchors.Length; index++)
        {
            var parts = unique[index];
            if (!parts.Select(c => c.Source).Distinct().Skip(1).Any())
                continue;
            foreach (var part in parts)
                absorbed.Add(part.Id);
            if (addReference)
                Add(int.MaxValue, full, anchors[index].Object);
            reconciled++;
        }
        candidates.RemoveAll(candidate => absorbed.Contains(candidate.Id));
        return (reconciled, absorbed.Count);
    }

    private static bool FitsLargeObject(Candidate candidate, TileBounds anchor)
    {
        double joint = candidate.Bounds.Intersect(anchor).Area;
        if (Ratio(joint, candidate.Area) < .72)
            return false;
        var visible = anchor.Intersect(candidate.Tile.Bounds);
        double visibleCoverage = Ratio(joint, visible.Area);
        if (candidate.Area < anchor.Area * .025)
            return candidate.Cut != Edge.None && visible.Area < anchor.Area * .04 && visibleCoverage >= .35;
        // 完全落在大框内的小目标可以独立存在，须有切边或足够接近大目标在本片的可见范围。
        return visibleCoverage >= .72 || candidate.Cut != Edge.None && visibleCoverage >= .22;
    }

    private static TileBounds BoxOf(VisionObject item) => new(item.CenterX - item.Width / 2, item.CenterY - item.Height / 2,
        item.CenterX + item.Width / 2, item.CenterY + item.Height / 2);

    private static bool IsLarge(TileBounds bounds, int tileWidth, int tileHeight) =>
        bounds.Width >= tileWidth * 1.10 || bounds.Height >= tileHeight * 1.10;

    public IReadOnlyList<VisionObject> Merge()
    {
        var output = new List<VisionObject>();
        var used = new bool[nextId];
        foreach (var byClass in candidates.GroupBy(c => c.Object.ClassId))
        {
            token.ThrowIfCancellationRequested();
            var items = byClass.ToArray();
            var index = new SpatialNode(items, 0, items.Length, token);
            foreach (var anchor in items.OrderBy(c => c.Cut != Edge.None).ThenByDescending(c => c.Object.Confidence)
                         .ThenBy(c => c.Id))
            {
                token.ThrowIfCancellationRequested();
                if (used[anchor.Id])
                    continue;
                used[anchor.Id] = true;
                var group = new List<Candidate> { anchor };
                var sources = new HashSet<int> { anchor.Source };
                var frontier = new Queue<Candidate>();
                frontier.Enqueue(anchor);
                bool stitching = false;
                while (frontier.TryDequeue(out var pivot))
                {
                    bool isAnchor = pivot.Id == anchor.Id;
                    var matches = index.Find(pivot.Bounds, token)
                        .Where(other => !used[other.Id] && !sources.Contains(other.Source))
                        .Select(other => (Other: other, Match: Compare(pivot, other)))
                        .Where(pair => pair.Match.Score > 0)
                        .GroupBy(pair => pair.Other.Source);
                    foreach (var fromSource in matches)
                    {
                        var best = fromSource.OrderByDescending(pair => pair.Match.Score).ThenBy(pair => pair.Other.Id).First();
                        // 只有跨切线的互补观测能继续扩展。每一步用原始观测核对，禁止放大的合并框吸入邻近目标。
                        if (!isAnchor && !best.Match.Stitch)
                            continue;
                        if (best.Match.Stitch &&
                            (fromSource.Skip(1).Any() || index.Find(best.Other.Bounds, token).Any(other =>
                                other.Source == pivot.Source && other.Id != pivot.Id && Compare(best.Other, other).Score > 0)))
                            continue;
                        if (best.Match.Stitch && group.Any(member =>
                                member.Bounds.Intersect(best.Other.Tile.Bounds).Area > 0 &&
                                best.Other.Bounds.Intersect(member.Tile.Bounds).Area > 0 &&
                                Compare(member, best.Other).Score == 0))
                            continue;
                        group.Add(best.Other);
                        sources.Add(best.Other.Source);
                        used[best.Other.Id] = true;
                        if (best.Match.Stitch)
                        {
                            frontier.Enqueue(best.Other);
                            stitching = true;
                        }
                    }
                }
                output.Add(Fuse(group, stitching));
            }
        }
        candidates.Clear();
        return output.OrderByDescending(obj => obj.Confidence).ToArray();
    }

    private (double Score, bool Stitch) Compare(Candidate a, Candidate b)
    {
        if (a.Source == b.Source)
            return default;
        var shared = a.Tile.Bounds.Intersect(b.Tile.Bounds);
        var intersection = a.Bounds.Intersect(b.Bounds);
        if (shared.Area <= 0 || intersection.Area <= 0)
            return default;

        double joint = intersection.Area;
        if (a.Polygon is { } ap && b.Polygon is { } bp)
            joint = Cv2.IntersectConvexConvex(ap, bp, out _);
        if (joint <= 0 || !CompatiblePose(a, b, shared))
            return default;
        double iou = Ratio(joint, a.Area + b.Area - joint);
        double ios = Ratio(joint, Math.Min(a.Area, b.Area));
        double sharedScore = 0;
        if (task == "segment")
        {
            if (a.Object.Mask is not { } am || b.Object.Mask is not { } bm)
                return default;
            var (both, left, right) = MaskOverlap(am, bm, shared);
            if (both == 0)
                return default;
            sharedScore = Ratio(both, left + right - both);
            if (sharedScore < .50)
                return default;
        }

        // 高度重合更符合重复观测。即使恰好贴着相反的切线，也可以直接选一个框。
        if (iou >= .65)
            return (iou, false);

        bool complementary = OppositeCuts(a, b) &&
            a.Bounds.Intersect(shared).Area < a.Bounds.Area && b.Bounds.Intersect(shared).Area < b.Bounds.Area;
        if (complementary)
        {
            if (a.Polygon is { } && a.Object.Width > 1.2f * a.Object.Height &&
                b.Object.Width > 1.2f * b.Object.Height && AngleDistance(a.Object.Angle, b.Object.Angle) > MathF.PI / 9)
                return default;
            if (task != "segment")
            {
                double left = VisibleArea(a, shared), right = VisibleArea(b, shared);
                sharedScore = Ratio(joint, left + right - joint);
            }
            if (sharedScore >= .65)
                return (sharedScore, true);
        }
        if (iou >= .55)
            return (iou, false);
        if ((a.Cut == Edge.None && b.Cut != Edge.None && b.Area < a.Area ||
             b.Cut == Edge.None && a.Cut != Edge.None && a.Area < b.Area) && ios >= .80)
            return (ios, false);
        return default;
    }

    private static bool OppositeCuts(Candidate a, Candidate b) =>
        (a.Tile.X < b.Tile.X && a.Tile.Right < b.Tile.Right && a.Cut.HasFlag(Edge.Right) && b.Cut.HasFlag(Edge.Left)) ||
        (b.Tile.X < a.Tile.X && b.Tile.Right < a.Tile.Right && b.Cut.HasFlag(Edge.Right) && a.Cut.HasFlag(Edge.Left)) ||
        (a.Tile.Y < b.Tile.Y && a.Tile.Bottom < b.Tile.Bottom && a.Cut.HasFlag(Edge.Bottom) && b.Cut.HasFlag(Edge.Top)) ||
        (b.Tile.Y < a.Tile.Y && b.Tile.Bottom < a.Tile.Bottom && b.Cut.HasFlag(Edge.Bottom) && a.Cut.HasFlag(Edge.Top));

    private static double VisibleArea(Candidate c, TileBounds shared) => c.Polygon is { } polygon
        ? Cv2.IntersectConvexConvex(polygon, Rectangle(shared), out _)
        : c.Bounds.Intersect(shared).Area;

    private static bool CompatiblePose(Candidate a, Candidate b, TileBounds shared)
    {
        int compared = 0, consistent = 0;
        float tolerance = Math.Max(4, Math.Min(Math.Max(a.Bounds.Width, a.Bounds.Height),
            Math.Max(b.Bounds.Width, b.Bounds.Height)) * .15f);
        for (int i = 0; i < Math.Min(a.Object.Keypoints.Count, b.Object.Keypoints.Count); i++)
        {
            var p = a.Object.Keypoints[i];
            var q = b.Object.Keypoints[i];
            if (p.Confidence <= .5f || q.Confidence <= .5f || NearCut(a, p) || NearCut(b, q) ||
                !Contains(shared, p) || !Contains(shared, q))
                continue;
            compared++;
            float dx = p.X - q.X, dy = p.Y - q.Y;
            if (dx * dx + dy * dy <= tolerance * tolerance)
                consistent++;
        }
        return compared == 0 || consistent * 2 > compared;
    }

    private VisionObject Fuse(List<Candidate> group, bool stitch)
    {
        var anchor = group[0].Object;
        if (group.Count == 1)
            return anchor;
        var fused = anchor;
        if (stitch)
        {
            if (rotated)
            {
                var fit = Cv2.MinAreaRect(group.SelectMany(c => c.Polygon!));
                float w = fit.Size.Width, h = fit.Size.Height, angle = fit.Angle * MathF.PI / 180;
                if (h > w)
                {
                    (w, h) = (h, w);
                    angle += MathF.PI / 2;
                }
                fused = fused with { CenterX = fit.Center.X, CenterY = fit.Center.Y, Width = w, Height = h,
                    Angle = (angle % MathF.PI + MathF.PI) % MathF.PI };
            }
            else
                fused = WithBox(fused, group.Select(c => c.Bounds).Aggregate((a, b) => a.Union(b)));
            if (task == "segment")
                fused = fused with { Mask = UnionMasks(group.Select(c => c.Object.Mask).OfType<InstanceMask>().ToArray()) };
        }
        if (anchor.Keypoints.Count != 0)
        {
            var points = anchor.Keypoints.ToArray();
            for (int i = 0; i < points.Length; i++)
            {
                var best = group.Where(candidate => candidate.Object.Keypoints.Count > i)
                    .Select(candidate => (Point: candidate.Object.Keypoints[i], Candidate: candidate))
                    .OrderByDescending(pair => pair.Point.Confidence > .5f && !NearCut(pair.Candidate, pair.Point))
                    .ThenByDescending(pair => pair.Point.Confidence).First();
                points[i] = best.Point;
            }
            fused = fused with { Keypoints = points };
        }
        return fused;
    }

    private static bool Contains(TileBounds b, Keypoint p) =>
        p.X >= b.Left && p.X < b.Right && p.Y >= b.Top && p.Y < b.Bottom;

    private static bool NearCut(Candidate c, Keypoint p) =>
        (c.Cut.HasFlag(Edge.Left) && p.X <= c.Tile.X + EdgeTolerance) ||
        (c.Cut.HasFlag(Edge.Right) && p.X >= c.Tile.Right - EdgeTolerance) ||
        (c.Cut.HasFlag(Edge.Top) && p.Y <= c.Tile.Y + EdgeTolerance) ||
        (c.Cut.HasFlag(Edge.Bottom) && p.Y >= c.Tile.Bottom - EdgeTolerance);

    private static VisionObject WithBox(VisionObject obj, TileBounds bounds) => obj with
    {
        CenterX = (bounds.Left + bounds.Right) / 2, CenterY = (bounds.Top + bounds.Bottom) / 2,
        Width = bounds.Width, Height = bounds.Height
    };

    private static Point2f[] Rectangle(TileBounds b) =>
        [new(b.Left, b.Top), new(b.Right, b.Top), new(b.Right, b.Bottom), new(b.Left, b.Bottom)];

    private static double Ratio(double numerator, double denominator) =>
        denominator > 0 ? Math.Clamp(numerator / denominator, 0, 1) : 0;

    private static float AngleDistance(float a, float b)
    {
        float difference = Math.Abs(a - b) % MathF.PI;
        return Math.Min(difference, MathF.PI - difference);
    }

    private static InstanceMask? TranslateMask(InstanceMask? mask, TileArea tile)
    {
        if (mask is null)
            return null;
        int left = Math.Max(0, mask.X), top = Math.Max(0, mask.Y);
        int w = Math.Min(tile.Width, mask.X + mask.Width) - left;
        int h = Math.Min(tile.Height, mask.Y + mask.Height) - top;
        if (w <= 0 || h <= 0)
            return null;
        if (w == mask.Width && h == mask.Height)
            return mask with { X = left + tile.X, Y = top + tile.Y };
        var cropped = new byte[checked(w * h)];
        for (int y = 0; y < h; y++)
            Array.Copy(mask.Pixels, (top - mask.Y + y) * mask.Width + left - mask.X, cropped, y * w, w);
        return new(left + tile.X, top + tile.Y, w, h, cropped);
    }

    private (long Both, long Left, long Right) MaskOverlap(InstanceMask a, InstanceMask b, TileBounds bounds)
    {
        var ar = new TileArea(a.X, a.Y, a.Width, a.Height).Bounds.Intersect(bounds);
        var br = new TileArea(b.X, b.Y, b.Width, b.Height).Bounds.Intersect(bounds);
        if (ar.Intersect(br).Area == 0)
            return default;
        long left = 0, right = 0, both = 0;
        for (int y = (int)Math.Min(ar.Top, br.Top); y < Math.Max(ar.Bottom, br.Bottom); y++)
        {
            token.ThrowIfCancellationRequested();
            for (int x = (int)Math.Min(ar.Left, br.Left); x < Math.Max(ar.Right, br.Right); x++)
            {
                bool ap = MaskPixel(a, x, y), bp = MaskPixel(b, x, y);
                if (ap) left++;
                if (bp) right++;
                if (ap && bp) both++;
            }
        }
        return (both, left, right);
    }

    private static bool MaskPixel(InstanceMask mask, int x, int y) =>
        (uint)(x - mask.X) < (uint)mask.Width && (uint)(y - mask.Y) < (uint)mask.Height &&
        mask.Pixels[(y - mask.Y) * mask.Width + x - mask.X] != 0;

    private InstanceMask? UnionMasks(InstanceMask[] masks)
    {
        if (masks.Length < 2)
            return masks.FirstOrDefault();
        int x = masks.Min(m => m.X), y = masks.Min(m => m.Y);
        int w = masks.Max(m => m.X + m.Width) - x, h = masks.Max(m => m.Y + m.Height) - y;
        var pixels = new byte[checked(w * h)];
        foreach (var mask in masks)
            for (int row = 0; row < mask.Height; row++)
            {
                token.ThrowIfCancellationRequested();
                int destination = (row + mask.Y - y) * w + mask.X - x;
                int source = row * mask.Width;
                for (int col = 0; col < mask.Width; col++)
                    pixels[destination + col] |= mask.Pixels[source + col];
            }
        return new(x, y, w, h, pixels);
    }

    /// <summary>包围盒树，按最长方向分割。每个候选只存一次，大框也不需填充多个网格格子。</summary>
    private sealed class SpatialNode
    {
        private readonly Candidate[] items;
        private readonly int start, count;
        private readonly TileBounds bounds;
        private readonly SpatialNode? left, right;

        public SpatialNode(Candidate[] items, int start, int count, CancellationToken token)
        {
            token.ThrowIfCancellationRequested();
            this.items = items;
            this.start = start;
            this.count = count;
            bounds = items[start].Bounds;
            for (int i = start + 1; i < start + count; i++)
                bounds = bounds.Union(items[i].Bounds);
            if (count <= 16)
                return;
            bool x = bounds.Width >= bounds.Height;
            Array.Sort(items, start, count, Comparer<Candidate>.Create((a, b) => x
                ? a.Object.CenterX.CompareTo(b.Object.CenterX) : a.Object.CenterY.CompareTo(b.Object.CenterY)));
            int middle = count / 2;
            left = new(items, start, middle, token);
            right = new(items, start + middle, count - middle, token);
        }

        public IEnumerable<Candidate> Find(TileBounds query, CancellationToken token)
        {
            token.ThrowIfCancellationRequested();
            if (bounds.Intersect(query).Area == 0)
                yield break;
            if (left is not null)
            {
                foreach (var item in left.Find(query, token)) yield return item;
                foreach (var item in right!.Find(query, token)) yield return item;
            }
            else
                for (int i = start; i < start + count; i++)
                    if (items[i].Bounds.Intersect(query).Area > 0)
                        yield return items[i];
        }
    }
}
