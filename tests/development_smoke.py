"""Verify IDE build outputs, design sample and both native configurations on supplied models."""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
ARTIFACTS = ROOT / "artifacts"
CASES = [
    ("detection", "yolo11n.fp16", "bus.jpg"),
    ("classification", "yolo11n-cls.fp32", "分类测试香蕉.bmp"),
    ("segmentation", "yolo11n-seg.fp32", "bus.jpg"),
    ("pose", "yolo11n-pose.fp32", "bus.jpg"),
    ("obb", "yolo11n-obb.fp32", "OBB测试飞机场2.bmp"),
]


# 启动指定构建配置的程序并限时等待退出；非零退出码或超时使测试立即失败。
def run(exe, *args):
    subprocess.run([str(exe), *map(str, args)], check=True, timeout=90)


report = {"configurations": {}, "cases": []}
for config in ("Debug", "Release"):
    app = ROOT / f"src/VisionWpf/bin/{config}/net8.0-windows"
    native = ROOT / f"native/bin/x64/{config}"
    for extension in ("dll", "pdb"):
        assert (app / f"VisionNative.{extension}").read_bytes() == (
            native / f"VisionNative.{extension}"
        ).read_bytes()
    assert (ROOT / "native/cuda/vision_kernels.cu").read_bytes() in (native / "VisionNative.dll").read_bytes()
    report["configurations"][config] = {"matchingDllPdb": True, "currentCudaEmbedded": True}
    exe = app / "VisionStudio.exe"
    if config == "Debug":
        run(exe, "--design-smoke", ARTIFACTS / "vs-design-preview.png")
        report["designSampleRendered"] = True
    for task, model, media in CASES:
        screenshot = ARTIFACTS / f"vs-{config.lower()}-{task}.png"
        run(exe, "--smoke", ROOT / f"models/{model}.json", MEDIA / media, screenshot)
        loaded = Path(Path(str(screenshot) + ".native.txt").read_text(encoding="utf-8"))
        assert loaded.samefile(app / "VisionNative.dll"), loaded
        report["cases"].append(
            {"configuration": config, "task": task, "loadedNative": str(loaded), "passed": True}
        )
        print(f"{config}: {task} passed", flush=True)

original = json.loads((ARTIFACTS / "original-files.sha256.json").read_text(encoding="utf-8"))
changed = [
    path
    for path, digest in original.items()
    if hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest
]
assert not changed, changed
report["originalFiles"] = {"verified": len(original), "changed": changed}
incremental = ARTIFACTS / "vs-incremental-validation.json"
if incremental.exists():
    report["cudaIncrementalBuild"] = json.loads(incremental.read_text(encoding="utf-8"))
    assert all(report["cudaIncrementalBuild"].values())
report["passed"] = True
(ARTIFACTS / "development-validation.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("Development build/runtime checks passed.")
