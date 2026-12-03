"""Adjacent old/new Release measurements; one GPU workload at a time. Not a throughput guarantee."""

import json
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/refactor-performance"
MEDIA = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
BASELINE = ROOT / "artifacts/refactor-baseline-20261013/harness/VisionHarness.exe"
CURRENT = ROOT / "tests/VisionHarness/bin/Release/net8.0-windows/VisionHarness.exe"
CASES = [
    ("detect", "yolo11n.fp16", "bus.jpg"),
    ("classify", "yolo11n-cls.fp32", "分类测试香蕉.bmp"),
    ("segment", "yolo11n-seg.fp32", "bus.jpg"),
    ("pose", "yolo11n-pose.fp32", "bus.jpg"),
    ("obb", "yolo11n-obb.fp32", "OBB测试飞机场2.bmp"),
]
report = {
    "method": "3 adjacent pairs; reverse order on pair 2; 5 warmups + 100 measured calls; Release; SDK only, excludes GenerateImage",
    "cases": [],
}
for task, model, media in CASES:
    values = {"before": [], "after": []}
    for pair in range(3):
        for label in ["before", "after"] if pair % 2 == 0 else ["after", "before"]:
            folder = OUTPUT / task / f"{pair}-{label}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "local.settings.json").write_bytes((ROOT / "local.settings.json").read_bytes())
            env = {k.upper(): v for k, v in os.environ.items() if k.upper() != "VISION_VALIDATION_OUTPUT"}
            exe = BASELINE if label == "before" else CURRENT
            run = subprocess.run(
                [str(exe), str(folder), str(ROOT / f"models/{model}.json"), str(MEDIA / media), "100"],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            (folder / "run.log").write_text(run.stdout + run.stderr, encoding="utf-8")
            run.check_returncode()
            result = json.loads(
                next((folder / "artifacts/validation").glob("*/result.json")).read_text(encoding="utf-8")
            )
            values[label].append(result["Timing"])
    before = statistics.median(x["SdkP50"] for x in values["before"])
    after = statistics.median(x["SdkP50"] for x in values["after"])
    item = {
        "task": task,
        "model": model,
        "beforeSdkP50Ms": before,
        "afterSdkP50Ms": after,
        "ratio": after / before,
        "measurements": values,
    }
    report["cases"].append(item)
    print(json.dumps({k: v for k, v in item.items() if k != "measurements"}), flush=True)
(ROOT / "artifacts/refactor-performance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
