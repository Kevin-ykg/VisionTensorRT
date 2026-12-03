"""只在新项目内写本机运行库路径；复制到其他电脑后应重新执行。

此配置不是模型契约。JSON 模型描述 engine，local.settings.json 描述 DLL/CUDA。
SDK 优先加载应用目录同配置的 VisionNative.dll，下列 Release 路径是兜底。
"""

import argparse
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def main():
    """命令行入口；所有外部进程和写盘操作都由显式运行脚本触发。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensorrt", type=Path, required=True, help="Full path to nvinfer_11.dll")
    parser.add_argument("--cuda", type=Path, default=Path(os.environ.get("CUDA_PATH", "")) / "bin")
    args = parser.parse_args()
    native = root / "native/bin/x64/Release/VisionNative.dll"
    for path in [args.tensorrt, args.cuda]:
        if not path.exists():
            raise FileNotFoundError(path)
    settings = {
        "NativeLibrary": str(native),
        "TensorRtLibrary": str(args.tensorrt.resolve()),
        "CudaBin": str(args.cuda.resolve()),
    }
    (root / "local.settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print("Wrote", root / "local.settings.json")


if __name__ == "__main__":
    main()
