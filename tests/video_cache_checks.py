"""验证保存开关、并行缓存和视频性能；所有 GPU 子进程串行运行，输出保存在独立目录。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
OUTPUT = ROOT / "artifacts/video-cache-20261014"
MANIFEST = ROOT / "models/batch/detect_fp16/yolo11n.b1-4-8.fp16.json"


def run(app, flag, manifest, media, screenshot, *extra):
    """复用真正的 WPF/SDK/原生库路径；等待退出并保留异常日志。"""
    screenshot.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(screenshot) + ".log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [str(app), flag, str(manifest), str(media), str(screenshot), *map(str, extra)],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=150,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    error = Path(str(screenshot) + ".error.txt")
    assert result.returncode == 0, error.read_text(encoding="utf-8") if error.exists() else result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="额外运行 300 帧重复性能对照")
    parser.add_argument("--baseline", type=Path, help="优化前 VisionStudio.exe；必须保留同目录依赖")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "artifacts/result-cache"
    existing = set(cache.iterdir()) if cache.exists() else set()

    # 完整保存回归覆盖五任务、动态/固定尾批、停止、自然结束及所有输出帧/JSON 配对。
    env = os.environ.copy()
    env["VISION_TEST_OUTPUT"] = str(OUTPUT / "save")
    subprocess.run([sys.executable, str(ROOT / "tests/view_save_checks.py")], cwd=ROOT, env=env, check=True)

    preview = []
    for config in ("Release", "Debug"):
        app = ROOT / f"src/VisionWpf/bin/{config}/net8.0-windows/VisionStudio.exe"
        cases = [
            ("image", "--preview-smoke", MANIFEST, MEDIA / "bus.jpg", (), 0),
            (
                "segment-image",
                "--preview-smoke",
                ROOT / "models/yolo11n-seg.fp32.json",
                MEDIA / "bus.jpg",
                (),
                0,
            ),
            ("dynamic", "--video-preview-smoke", MANIFEST, MEDIA / "测试.mp4", (4, 61), 61),
            (
                "fixed-tail",
                "--video-preview-smoke",
                ROOT / "models/batch/detect_fixed/yolo11n.b4.fp32.json",
                MEDIA / "测试.mp4",
                (4, 61),
                61,
            ),
            ("stop", "--stop-preview-smoke", MANIFEST, MEDIA / "测试.mp4", (4, 7), 7),
            (
                "complete",
                "--video-preview-smoke",
                MANIFEST,
                OUTPUT / "save/完整13帧测试输入.mp4",
                (4, 1000),
                13,
            ),
        ]
        for name, flag, manifest, media, extra, expected in cases:
            shot = OUTPUT / "preview" / f"{config}-{name}.png"
            run(app, flag, manifest, media, shot, *extra)
            state = json.loads(Path(str(shot) + ".saving.json").read_text(encoding="utf-8"))
            assert not state["EnableResultSaving"] and not state["HasResultCache"] and not state["CanSave"]
            assert state["CachedFrameCount"] == 0 and state["hasPreview"] and state["VideoFrames"] == expected
            if expected:
                fps = json.loads(Path(str(shot) + ".fps.json").read_text(encoding="utf-8"))
                assert fps["VideoFrames"] == expected and fps["VideoAverageFps"] > 0
                assert "仅预览" in fps["VideoProgressText"]
            preview.append({"configuration": config, "case": name, **state})
            print(f"{config} preview {name}: passed", flush=True)

    benchmark = []
    if args.benchmark:
        app = ROOT / "src/VisionWpf/bin/Release/net8.0-windows/VisionStudio.exe"
        variants = {"parallel-saving": (app, "--video-smoke"), "preview-only": (app, "--video-preview-smoke")}
        if args.baseline:
            assert args.baseline.is_file(), args.baseline
            variants["before-serial"] = (args.baseline.resolve(), "--video-smoke")
            before_dll = args.baseline.parent / "VisionNative.dll"
            after_dll = app.parent / "VisionNative.dll"
            assert (
                hashlib.sha256(before_dll.read_bytes()).digest()
                == hashlib.sha256(after_dll.read_bytes()).digest()
            ), "性能对照应使用相同原生算法 DLL"
        names = list(variants)
        for repeat in range(3):
            # 轮换顺序，避免总由某一版本承担冷启动/后续温度变化。
            for name in names[repeat:] + names[:repeat]:
                exe, flag = variants[name]
                shot = OUTPUT / "performance" / f"{repeat + 1}-{name}.png"
                run(exe, flag, MANIFEST, MEDIA / "测试.mp4", shot, 4, 300)
                data = json.loads(Path(str(shot) + ".fps.json").read_text(encoding="utf-8"))
                assert (
                    data["VideoFrames"] == 300
                    and data["VideoBatches"] == 75
                    and data["SelectedBatchSize"] == 4
                )
                if name != "before-serial":
                    state = json.loads(Path(str(shot) + ".saving.json").read_text(encoding="utf-8"))
                    assert state["CachedFrameCount"] == (300 if name == "parallel-saving" else 0)
                    assert state["CanSave"] == (name == "parallel-saving")
                benchmark.append({"variant": name, "repeat": repeat + 1, **data})
                print(f"{name}: {data['VideoAverageFps']:.2f} FPS", flush=True)

    assert not (set(cache.iterdir()) - existing), "本次运行遗留了未收尾的缓存会话"
    report = {
        "passed": True,
        "preview": preview,
        "benchmark": benchmark,
        "medianFps": {
            name: statistics.median(row["VideoAverageFps"] for row in benchmark if row["variant"] == name)
            for name in dict.fromkeys(row["variant"] for row in benchmark)
        },
        "measurement": "Offscreen real WPF pipeline, 1280x720 测试.mp4, batch=4, first 300 frames. New FPS includes cache drain/finalization; old FPS excluded finalization. Not display refresh FPS.",
        "cacheCleaned": True,
    }
    (OUTPUT / "verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saving toggle and parallel cache checks passed.", flush=True)


if __name__ == "__main__":
    main()
