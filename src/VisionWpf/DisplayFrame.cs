using System.Windows.Media.Imaging;
using VisionSdk;

namespace VisionWpf;

/// <summary>一帧可跨线程交付的显示数据；Image 已冻结，计时属于整批，ValidImages 不包含尾批补图。</summary>
public sealed record DisplayFrame(BitmapSource Image, Prediction Prediction, int BatchSize = 1, int ValidImages = 1,
    ImageTileSummary? Tiles = null);
