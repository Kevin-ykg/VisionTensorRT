# .pt 先离线导出 ONNX，再构建纯 TensorRT plan 与配套 JSON；应用不直接加载 .pt。
# ImageSize 是固定输入像素边长；BatchSize 在动态模式表示 opt，在固定模式表示唯一 B。
# MinBatchSize/MaxBatchSize 仅限定动态 profile；Precision 是构建策略，运行时 I/O 仍为 FP32。
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [Parameter(Mandatory = $true)][string]$Python,
    [ValidateSet('fp32', 'fp16')][string]$Precision = 'fp16',
    [ValidateRange(1, 8192)][int]$ImageSize = 640,
    [string]$OutputDirectory = (Join-Path $PSScriptRoot 'models'),
    [ValidateRange(1, 64)][int]$BatchSize = 1,
    [ValidateRange(1, 64)][int]$MinBatchSize = 1,
    [ValidateRange(1, 64)][int]$MaxBatchSize = 1,
    [switch]$DynamicBatch
)

$ErrorActionPreference = 'Stop'
$sourceModel = (Resolve-Path -LiteralPath $Model).Path
# 使用独立输出目录可并存多个训练实验的 best.pt；不修改训练目录中的权重。
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
if ($DynamicBatch -and ($MinBatchSize -gt $BatchSize -or $BatchSize -gt $MaxBatchSize)) {
    throw 'Batch range must satisfy MinBatchSize <= BatchSize <= MaxBatchSize.'
}
if (!$DynamicBatch -and ($MinBatchSize -ne 1 -or $MaxBatchSize -ne 1)) {
    throw 'Use -DynamicBatch to specify MinBatchSize/MaxBatchSize, or only -BatchSize for a fixed batch.'
}

Push-Location $PSScriptRoot
try {
    # 导出器把权重副本与 ONNX 写入 output/exported，避免污染训练工程。
    if ([IO.Path]::GetExtension($sourceModel) -eq '.pt') {
        $exportDirectory = Join-Path $destination 'exported'
        $exportArguments = @('--batch', $BatchSize)
        if ($DynamicBatch) {
            $exportArguments += '--dynamic-batch'
        }
        & $Python tools/export_pt.py $sourceModel --imgsz $ImageSize --output $exportDirectory @exportArguments
        if ($LASTEXITCODE -ne 0) {
            throw 'PyTorch export failed.'
        }
        $sourceModel = Join-Path $exportDirectory ([IO.Path]::GetFileNameWithoutExtension($sourceModel) + '.onnx')
    }
    if ([IO.Path]::GetExtension($sourceModel) -ne '.onnx') {
        throw 'Expected .pt or .onnx input.'
    }

    # 动态模型设置 min/opt/max；固定模型三者须与 ONNX 的 B 一致。
    $buildArguments = @()
    if ($DynamicBatch) {
        $buildArguments = @('--batch-min', $MinBatchSize, '--batch-opt', $BatchSize, '--batch-max', $MaxBatchSize)
    }
    else {
        $buildArguments = @('--batch-opt', $BatchSize, '--batch-max', $BatchSize)
    }
    & $Python tools/prepare_models.py $sourceModel --precision $Precision --output $destination @buildArguments
    if ($LASTEXITCODE -ne 0) {
        throw 'TensorRT engine build failed.'
    }
}
finally {
    # 即使导出失败，也恢复调用脚本前的工作目录。
    Pop-Location
}
