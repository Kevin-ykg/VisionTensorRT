"""调用 Visual Studio 的 MSBuild，构建与 IDE 相同的 C++ / C# x64 工程。

构建依赖及匹配的 DLL/PDB 复制由项目引用和 build/VisionNative.targets 管理，
脚本只选择配置/入口，不另建一套与 Visual Studio 不一致的编译命令。
"""

import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    """命令行入口；所有外部进程和写盘操作都由显式运行脚本触发。"""
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--native-only", action="store_true")
    group.add_argument(
        "--managed-only", action="store_true", help="Build WPF and its SDK/native dependencies"
    )
    p.add_argument("--configuration", choices=["Debug", "Release"], default="Release")
    p.add_argument("--no-restore", action="store_true")
    args = p.parse_args()
    # Windows 环境变量名不区分大小写；MSBuild 原生任务拒绝 Path/PATH 重复项。
    env = {k.upper(): v for k, v in os.environ.items()}
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    env["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] = "1"
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
        / "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    vs = subprocess.check_output(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        env=env,
        text=True,
    ).strip()
    if not vs:
        raise RuntimeError("Visual Studio with .NET desktop and C++ desktop workloads is required")
    msbuild = Path(vs) / "MSBuild/Current/Bin/amd64/MSBuild.exe"
    target = (
        "native/VisionNative.vcxproj"
        if args.native_only
        else "src/VisionWpf/VisionWpf.csproj" if args.managed_only else "VisionTensorRT.sln"
    )
    command = [
        str(msbuild),
        target,
        "-m",
        "-nologo",
        "-verbosity:minimal",
        f"-p:Configuration={args.configuration}",
        "-p:Platform=x64",
    ]
    if not args.native_only and not args.no_restore:
        command += ["-restore", "-p:RestoreConfigFile=" + str(ROOT / "NuGet.Config"), "-p:NuGetAudit=false"]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
