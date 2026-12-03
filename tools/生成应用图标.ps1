# 从唯一的 XAML 矢量源生成多分辨率 ICO，避免 EXE、窗口和主界面图案不一致。
# 运行：powershell -STA -File tools/生成应用图标.ps1。无需第三方图像工具。
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationCore, PresentationFramework, WindowsBase
$assetDirectory = Join-Path (Split-Path $PSScriptRoot -Parent) 'src\VisionWpf\Assets'
$reader = [Xml.XmlReader]::Create((Join-Path $assetDirectory 'YoloVision.xaml'))
try {
    $resources = [Windows.Markup.XamlReader]::Load($reader)
}
finally {
    $reader.Dispose()
}

$drawing = $resources['YoloVisionIcon']
$images = @()
# 每个尺寸独立从矢量渲染，避免小图放大后边缘模糊。
foreach ($size in @(16, 24, 32, 48, 64, 128, 256)) {
    $visual = New-Object Windows.Media.DrawingVisual
    $context = $visual.RenderOpen()
    $context.DrawImage($drawing, (New-Object Windows.Rect(0, 0, $size, $size)))
    $context.Close()
    $bitmap = New-Object Windows.Media.Imaging.RenderTargetBitmap($size, $size, 96, 96, [Windows.Media.PixelFormats]::Pbgra32)
    $bitmap.Render($visual)
    $encoder = New-Object Windows.Media.Imaging.PngBitmapEncoder
    $encoder.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bitmap))
    $stream = New-Object IO.MemoryStream
    $encoder.Save($stream)
    $images += @{ Size = $size; Bytes = $stream.ToArray() }
    $stream.Dispose()
}

# ICO 目录条目 16 字节；尺寸 256 在头中编码为 0，内容为无损 PNG。
$output = [IO.File]::Create((Join-Path $assetDirectory 'YoloVision.ico'))
$writer = New-Object IO.BinaryWriter($output)
try {
    $writer.Write([UInt16]0)
    $writer.Write([UInt16]1)
    $writer.Write([UInt16]$images.Count)
    $offset = 6 + 16 * $images.Count
    foreach ($entry in $images) {
        $writer.Write([byte]($entry.Size % 256))
        $writer.Write([byte]($entry.Size % 256))
        $writer.Write([byte]0)
        $writer.Write([byte]0)
        $writer.Write([UInt16]1)
        $writer.Write([UInt16]32)
        $writer.Write([UInt32]$entry.Bytes.Length)
        $writer.Write([UInt32]$offset)
        $offset += $entry.Bytes.Length
    }
    # 目录中的 offset 指向随后依次写入的 PNG 数据块。
    foreach ($entry in $images) {
        $writer.Write([byte[]]$entry.Bytes)
    }
}
finally {
    $writer.Dispose()
}

[IO.File]::WriteAllBytes((Join-Path $assetDirectory 'YoloVision.png'), $images[-1].Bytes)
Write-Host '已生成 16–256 像素 ICO 和 256 像素预览。'
