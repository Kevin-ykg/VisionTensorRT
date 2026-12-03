using VisionSdk;
using VisionWpf;

internal static class ImageTileChecks
{
    public static void Run(Action<bool, string> check)
    {
        var grid = new ImageTileGrid(5472, 3648, new(640, 640, 128, 128, false));
        check(grid.Count == 77 && grid[76] == new TileArea(4832, 3008, 640, 640), "末片贴右下边");
        var zero = new ImageTileGrid(105, 41, new(50, 64, 0, 0, false));
        check(zero.Count == 3 && zero[2] == new TileArea(100, 0, 5, 41), "零重叠保留短边片");
        var one = new ImageTileGrid(49, 41, new(50, 64, 10, 0, true));
        check(one.Count == 1 && one[0] == new TileArea(0, 0, 49, 41), "小图不裁切");
        var first = new TileArea(0, 0, 100, 100);
        var second = new TileArea(80, 0, 100, 100);

        VisionObject Box(float x, float w, int cls = 0, float y = 40) =>
            new(cls, "目标", .9f, x, y, w, 20, 0, [], null);

        ImageTileMerger Merger(string task = "detect") => new(180, 100, task, CancellationToken.None);

        var merger = Merger();
        merger.Add(0, first, Box(90, 10));
        merger.Add(1, second, Box(10, 10));
        check(merger.Merge() is [{ CenterX: 90, Width: 10 }], "完整重复只保留一项");
        merger = Merger();
        merger.Add(0, first, Box(92, 16));
        merger.Add(1, second, Box(16, 24));
        check(merger.Merge() is [{ CenterX: 96, Width: 24 }], "保留一全一残中的完整目标");
        merger = Merger();
        merger.Add(0, first, Box(70, 60));
        merger.Add(1, second, Box(30, 60));
        check(merger.Merge() is [{ CenterX: 90, Width: 100 }], "两侧残片靠共享区域拼接");
        merger = Merger();
        merger.Add(0, first, Box(70, 60));
        merger.Add(1, second, Box(30, 60, y: 39));
        merger.Add(1, second, Box(30, 60, y: 42));
        check(merger.Merge().Count == 3, "多候选拼接保留独立观测");
        merger = Merger();
        merger.Add(0, first, Box(96, 8));
        merger.Add(1, new(100, 0, 80, 100), Box(4, 8));
        merger.Add(1, second, Box(16, 8, cls: 1));
        check(merger.Merge().Count == 3, "零重叠和不同类别不匹配");
        merger = Merger();
        merger.Add(2, new(100, 0, 80, 100), Box(85, 10), padded: true);
        merger.Add(2, new(100, 0, 80, 100), Box(78, 10), padded: true);
        check(merger.Merge() is [{ CenterX: 176.5f, Width: 7 }], "补边过滤及外边缘裁剪");

        var four = new ImageTileMerger(180, 180, "detect", CancellationToken.None);
        for (int i = 0; i < 4; i++)
        {
            int x = 80 * (i % 2), y = 80 * (i / 2);
            four.Add(i, new(x, y, 100, 100), Box(x == 0 ? 70 : 30, 60, y: y == 0 ? 70 : 30) with { Height = 60 });
        }
        check(four.Merge() is [{ CenterX: 90, CenterY: 90, Width: 100, Height: 100 }], "四片交点拼接");

        merger = Merger("pose");
        merger.Add(0, first, Box(70, 60) with { Keypoints = [new(50, 40, .8f), new(99, 40, .99f)] });
        merger.Add(1, second, Box(30, 60) with { Keypoints = [new(1, 40, .99f), new(40, 40, .8f)] });
        check(merger.Merge() is [{ Keypoints: [{ X: 50 }, { X: 120 }] }], "同编号关键点采用远离裁切线的观测");

        merger = Merger("segment");
        byte[] Pixels() => Enumerable.Repeat((byte)255, 60 * 20).ToArray();
        merger.Add(0, first, Box(70, 60) with { Mask = new(40, 30, 60, 20, Pixels()) });
        merger.Add(1, second, Box(30, 60) with { Mask = new(0, 30, 60, 20, Pixels()) });
        var mask = merger.Merge().Single().Mask!;
        check(mask is { X: 40, Y: 30, Width: 100, Height: 20 } && mask.Pixels.All(p => p == 255),
            "局部掩膜原图坐标和并集像素");

        merger = Merger("obb");
        merger.Add(0, first, Box(70, 60) with { Angle = .02f });
        merger.Add(1, second, Box(30, 60) with { Angle = MathF.PI - .02f });
        var obb = merger.Merge().Single();
        check(Math.Abs(obb.CenterX - 90) < 1 && obb.Width >= 99 && obb.Angle >= 0 && obb.Angle < MathF.PI,
            "旋转框跨弧度周期的接缝拟合");

        merger = new(240, 320, "detect", CancellationToken.None);
        var full = Box(100, 80, y: 140) with { Height = 240, Confidence = .96f };
        merger.Add(0, new(40, 0, 100, 100), Box(60, 76, y: 65) with { Height = 70 });
        merger.Add(1, new(40, 80, 100, 100), Box(48, 56, y: 50) with { Height = 100 });
        merger.Add(2, new(40, 160, 100, 100), Box(64, 65, y: 50) with { Height = 100 });
        merger.Add(2, new(40, 160, 100, 100), Box(32, 12, y: 55) with { Height = 25 });
        check(merger.HasLargeFragments(100, 100), "多片长残框触发整图参考");
        check(merger.ReconcileLargeObjects([full], 100, 100) == (1, 3), "用整图范围归并三个远距离残框");
        check(merger.Merge() is [{ CenterY: 140, Height: 240 }, { Width: 12 }],
            "整图参考保留独立小实例");

        merger = new(160, 300, "detect", CancellationToken.None);
        var leftPerson = Box(50, 42, y: 140) with { Height = 220, Confidence = .96f };
        var rightPerson = leftPerson with { CenterX = 97, Confidence = .93f };
        for (int i = 0; i < 3; i++)
        {
            int top = i * 80;
            var observation = new TileArea(0, top, 140, 100);
            float from = Math.Max(30, top) - top, to = Math.Min(250, top + 100) - top;
            merger.Add(i, observation, Box(50, 42, y: (from + to) / 2) with { Height = to - from });
            merger.Add(i, observation, Box(97, 42, y: (from + to) / 2) with { Height = to - from });
        }
        check(merger.ReconcileLargeObjects([leftPerson, rightPerson], 140, 100) == (2, 6), "分别校准相邻的两个大目标");
        check(merger.Merge() is [{ CenterX: 50 }, { CenterX: 97 }], "邻近的大目标仍保留两个实例");

        merger = new(340, 100, "detect", CancellationToken.None);
        for (int i = 0; i < 4; i++)
        {
            int left = i * 80;
            float from = Math.Max(40, left) - left, to = Math.Min(300, left + 100) - left;
            merger.Add(i, new(left, 0, 100, 100), Box((from + to) / 2, to - from));
        }
        check(merger.Merge() is [{ CenterX: 170, Width: 260 }], "没有整图框时沿接缝可靠归并四片长目标");

        merger = new(600, 400, "detect", CancellationToken.None);
        var partialOverview = Box(150, 80, y: 145) with { Height = 210, Confidence = .8f };
        var recovered = partialOverview with { CenterY = 161, Height = 242, Confidence = .91f };
        for (int i = 0; i < 4; i++)
        {
            int top = i * 80;
            float from = Math.Max(40, top) - top, to = Math.Min(322, top + 100) - top;
            merger.Add(i, new(100, top, 100, 100), Box(50, 80, y: (from + to) / 2) with { Height = to - from });
        }
        check(merger.FindReviewAreas([partialOverview], 100, 100) is [{ Bottom: >= 322 }],
            "复检区覆盖粗框之外仍有局部证据的尾部");
        var refs = merger.RefineReferences([partialOverview], [recovered], 100, 100);
        check(refs is [{ Height: 282 }] && merger.ReconcileLargeObjects(refs, 100, 100) == (1, 4),
            "区域复检与切线证据补齐粗图遗漏的第四段");
    }
}
