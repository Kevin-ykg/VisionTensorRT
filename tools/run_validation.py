"""Sequential GPU tests: do not run alongside engine building or other GPU workloads."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
ONNX = MEDIA.parent / "ONNX"


def main():
    """命令行入口；所有外部进程和写盘操作都由显式运行脚本触发。"""
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--numerics", action="store_true")
    args = p.parse_args()
    env = {k.upper(): v for k, v in os.environ.items()}
    harness = ROOT / "tests/VisionHarness/bin/Release/net8.0-windows/VisionHarness.exe"
    cases = [
        ("yolo11n", "detect", "bus.jpg"),
        ("yolo11n-cls", "classify", "分类测试香蕉.bmp"),
        ("yolo11n-seg", "segment", "bus.jpg"),
        ("yolo11n-pose", "pose", "bus.jpg"),
        ("yolo11n-obb", "obb", "OBB测试飞机场2.bmp"),
    ]
    for name, task, media in cases:
        for precision in ["fp32", "fp16"]:
            subprocess.run(
                [
                    str(harness),
                    str(ROOT),
                    str(ROOT / f"models/{name}.{precision}.json"),
                    str(MEDIA / media),
                    str(args.iterations),
                ],
                env=env,
                check=True,
            )
        if args.legacy:
            subprocess.run(
                [
                    str(ROOT / "tests/LegacyBaseline/bin/Release/net8.0-windows/LegacyBaseline.exe"),
                    str(ONNX / f"{name}.onnx"),
                    str(MEDIA / media),
                    task,
                    str(ROOT / f"artifacts/legacy-{task}.json"),
                    str(args.iterations),
                ],
                env=env,
                check=True,
            )
    for media in ["1.bmp", "2.bmp", "测试.mp4", "对焦测试.mp4"]:
        subprocess.run(
            [
                str(harness),
                str(ROOT),
                str(ROOT / "models/yolo11n.fp16.json"),
                str(MEDIA / media),
                str(args.iterations),
                "60",
            ],
            env=env,
            check=True,
        )
    for media in ["1.bmp", "2.bmp"]:
        subprocess.run(
            [
                str(harness),
                str(ROOT),
                str(ROOT / "models/yolo11n-seg.fp32.json"),
                str(MEDIA / media),
                str(args.iterations),
            ],
            env=env,
            check=True,
        )
    # Additional supplied model families and the standard, untransposed .pt export.
    for name in ["yolo11n-standard.fp32", "yolov8n.fp16", "yolov12n.fp16"]:
        manifest = ROOT / f"models/{name}.json"
        if manifest.exists():
            subprocess.run(
                [str(harness), str(ROOT), str(manifest), str(MEDIA / "bus.jpg"), str(args.iterations)],
                env=env,
                check=True,
            )
    if args.numerics:
        subprocess.run([sys.executable, str(ROOT / "tools/validate_numerics.py")], env=env, check=True)
        if (ROOT / "models/yolo11n-standard.fp32.json").exists():
            subprocess.run([sys.executable, str(ROOT / "tools/validate_pytorch.py")], env=env, check=True)


if __name__ == "__main__":
    main()
