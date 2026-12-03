using VisionSdk;

namespace VisionWpf;

internal sealed partial class ImageTileMerger
{
    private const int MaxReviewRegions = 4;

    /// <summary>整图框可能只覆盖大目标的一部分。只复检有多片支持且附近仍有残框的区域。</summary>
    public IReadOnlyList<TileArea> FindReviewAreas(IReadOnlyList<VisionObject> overview, int tileWidth, int tileHeight)
    {
        var image = new TileArea(0, 0, width, height).Bounds;
        var byClass = candidates.ToLookup(c => c.Object.ClassId);
        var proposals = new List<(TileArea Area, int Priority)>();
        foreach (var item in overview)
        {
            token.ThrowIfCancellationRequested();
            var box = BoxOf(item);
            if (item.Confidence < .5f || !IsLarge(box, tileWidth, tileHeight))
                continue;
            var nearby = Expand(box, Math.Min(tileWidth, box.Width * .32f), Math.Min(tileHeight, box.Height * .32f));
            var sources = new HashSet<int>();
            var review = box;
            int extensions = 0;
            foreach (var candidate in byClass[item.ClassId])
            {
                if (FitsLargeObject(candidate, box))
                {
                    sources.Add(candidate.Source);
                    continue;
                }

                double within = Ratio(candidate.Bounds.Intersect(box).Area, candidate.Area);
                if (candidate.Cut == Edge.None || candidate.Area < box.Area * .045 || within >= .88 ||
                    Ratio(candidate.Bounds.Intersect(nearby).Area, candidate.Area) < .40)
                    continue;

                var extension = candidate.Bounds;
                double sharedX = Math.Max(0, Math.Min(box.Right, extension.Right) - Math.Max(box.Left, extension.Left));
                double sharedY = Math.Max(0, Math.Min(box.Bottom, extension.Bottom) - Math.Max(box.Top, extension.Top));
                bool alongY = sharedX >= extension.Width * .70 &&
                    (extension.Top < box.Top || extension.Bottom > box.Bottom);
                bool alongX = sharedY >= extension.Height * .70 &&
                    (extension.Left < box.Left || extension.Right > box.Right);
                if (alongY)
                    review = review with { Top = Math.Min(review.Top, extension.Top), Bottom = Math.Max(review.Bottom, extension.Bottom) };
                if (alongX)
                    review = review with { Left = Math.Min(review.Left, extension.Left), Right = Math.Max(review.Right, extension.Right) };
                if (!alongX && !alongY)
                    continue;
                extensions++;
            }

            if (sources.Count < 2 || extensions == 0 && item.Confidence >= .7f)
                continue;
            bool growsX = review.Width - box.Width > tileWidth * .12f;
            bool growsY = review.Height - box.Height > tileHeight * .12f;
            float padX = Math.Max(tileWidth * .04f, box.Width * (growsY && !growsX ? .02f : .10f));
            float padY = Math.Max(tileHeight * .04f, box.Height * (growsX && !growsY ? .02f : .10f));
            review = Expand(review, padX, padY).Intersect(image);
            review = new(review.Left <= tileWidth * .12f ? 0 : review.Left,
                review.Top <= tileHeight * .12f ? 0 : review.Top,
                width - review.Right <= tileWidth * .12f ? width : review.Right,
                height - review.Bottom <= tileHeight * .12f ? height : review.Bottom);
            if (review.Area >= image.Area * .82)
                continue;
            int left = (int)Math.Floor(review.Left), top = (int)Math.Floor(review.Top);
            proposals.Add((new(left, top, (int)Math.Ceiling(review.Right) - left,
                (int)Math.Ceiling(review.Bottom) - top), Math.Min(extensions, 4) * 3 + sources.Count));
        }

        var selected = new List<TileArea>();
        foreach (var proposal in proposals.OrderByDescending(p => p.Priority))
        {
            var bounds = proposal.Area.Bounds;
            if (selected.Any(area => Ratio(area.Bounds.Intersect(bounds).Area,
                Math.Min(area.Bounds.Area, bounds.Area)) >= .82))
                continue;
            selected.Add(proposal.Area);
            if (selected.Count == MaxReviewRegions)
                break;
        }
        return selected;
    }

    /// <summary>接受有更多切片支持的完整区域框。相邻整图实例若同样吻合，则保留原观测。</summary>
    public IReadOnlyList<VisionObject> RefineReferences(IReadOnlyList<VisionObject> overview,
        IReadOnlyList<VisionObject> reviewed, int tileWidth, int tileHeight)
    {
        var references = overview.ToArray();
        var original = overview.Select(BoxOf).ToArray();
        var byClass = candidates.ToLookup(c => c.Object.ClassId);
        for (int i = 0; i < references.Length; i++)
        {
            token.ThrowIfCancellationRequested();
            var anchor = overview[i];
            var box = original[i];
            if (anchor.Confidence < .5f || !IsLarge(box, tileWidth, tileHeight))
                continue;
            var potential = byClass[anchor.ClassId];
            var (sourceCount, fragmentCount) = Support(potential, box);
            foreach (var item in reviewed)
            {
                if (item.ClassId != anchor.ClassId || item.Confidence < .7f || item.Confidence < anchor.Confidence - .12f)
                    continue;
                var found = BoxOf(item);
                if (found.Area > box.Area * 2.4 || Ratio(found.Intersect(box).Area, box.Area) < .66)
                    continue;
                double affinity = BoxIoU(found, box);
                if (affinity < .40 || Enumerable.Range(0, overview.Count).Any(other => other != i &&
                    overview[other].ClassId == anchor.ClassId && BoxIoU(found, original[other]) >= affinity * .9))
                    continue;
                var fitted = ExtendFromSharedObservations(found, potential, original, overview, i);
                var (newSources, newFragments) = Support(potential, fitted);
                if (newSources < Math.Max(2, sourceCount) || newFragments < fragmentCount ||
                    newSources == sourceCount && newFragments == fragmentCount &&
                    item.Confidence < references[i].Confidence + .08f)
                    continue;
                references[i] = WithBox(item, fitted);
                (sourceCount, fragmentCount) = (newSources, newFragments);
            }
        }
        return references;
    }

    private TileBounds ExtendFromSharedObservations(TileBounds found, IEnumerable<Candidate> observations,
        TileBounds[] original, IReadOnlyList<VisionObject> overview, int reference)
    {
        var extended = found;
        foreach (var candidate in observations)
        {
            token.ThrowIfCancellationRequested();
            var part = candidate.Bounds;
            double overlap = found.Intersect(part).Area;
            double fraction = Ratio(overlap, candidate.Area);
            if (fraction < .45 || fraction >= .72 ||
                Ratio(overlap, found.Intersect(candidate.Tile.Bounds).Area) < .72)
                continue;
            if (Enumerable.Range(0, original.Length).Any(other => other != reference &&
                overview[other].ClassId == candidate.Object.ClassId && overview[other].Confidence >= .45f &&
                Ratio(original[other].Intersect(part).Area, candidate.Area) >= .72))
                continue;

            // 以复检框为固定参照，只沿有共享观测的切缝延至残片外沿。
            if (candidate.Cut.HasFlag(Edge.Top) && part.Bottom > found.Bottom && part.Top >= found.Top)
                extended = extended with { Bottom = Math.Max(extended.Bottom, part.Bottom) };
            if (candidate.Cut.HasFlag(Edge.Bottom) && part.Top < found.Top && part.Bottom <= found.Bottom)
                extended = extended with { Top = Math.Min(extended.Top, part.Top) };
            if (candidate.Cut.HasFlag(Edge.Left) && part.Right > found.Right && part.Left >= found.Left)
                extended = extended with { Right = Math.Max(extended.Right, part.Right) };
            if (candidate.Cut.HasFlag(Edge.Right) && part.Left < found.Left && part.Right <= found.Right)
                extended = extended with { Left = Math.Min(extended.Left, part.Left) };
        }
        return extended;
    }

    public VisionObject? ReviewObservation(VisionObject local, TileArea area)
    {
        var mapped = local with { CenterX = local.CenterX + area.X, CenterY = local.CenterY + area.Y };
        var box = BoxOf(mapped);
        if (area.X > 0 && box.Left <= area.X + CutTolerance(area.Width) ||
            area.Y > 0 && box.Top <= area.Y + CutTolerance(area.Height) ||
            area.Right < width && box.Right >= area.Right - CutTolerance(area.Width) ||
            area.Bottom < height && box.Bottom >= area.Bottom - CutTolerance(area.Height))
            return null;
        return mapped;
    }

    private (int Sources, int Fragments) Support(IEnumerable<Candidate> candidates, TileBounds bounds)
    {
        var sources = new HashSet<int>();
        int fragments = 0;
        foreach (var candidate in candidates)
        {
            token.ThrowIfCancellationRequested();
            if (!FitsLargeObject(candidate, bounds))
                continue;
            sources.Add(candidate.Source);
            fragments++;
        }
        return (sources.Count, fragments);
    }

    private static double BoxIoU(TileBounds a, TileBounds b)
    {
        double overlap = a.Intersect(b).Area;
        return Ratio(overlap, a.Area + b.Area - overlap);
    }

    private static TileBounds Expand(TileBounds box, float x, float y) =>
        new(box.Left - x, box.Top - y, box.Right + x, box.Bottom + y);
}
