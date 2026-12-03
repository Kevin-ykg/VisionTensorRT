# 脚本只负责选择配置，实际依赖顺序和 DLL/PDB 复制由 MSBuild 项目定义。
# Python 指向安装构建工具所需依赖的解释器；Configuration 同时决定 C++ 与 C# 的输出目录。
param(
    [string]$Python = 'python',
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release'
)

$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & $Python tools/build.py --configuration $Configuration
    if ($LASTEXITCODE -ne 0) {
        throw 'Build failed; see compiler output.'
    }
}
finally {
    Pop-Location
}
