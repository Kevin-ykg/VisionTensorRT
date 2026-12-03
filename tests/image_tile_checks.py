"""串行运行真实 WPF / TensorRT，校验整图与切片导出并记录延迟及资源采样。"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "detect": ("batch/detect_fp16/yolo11n.b1-4-8.fp16", "50people.jpg", 4, 640, 640, 128, 128, 77, 20, 0),
    "fixed1": ("yolo11n.fp32", "bus.jpg", 1, 640, 640, 128, 128, 4, 4, 0),
    "fixed4": ("batch/detect_fixed/yolo11n.b4.fp32", "bus.jpg", 4, 1000, 400, 0, 0, 3, 1, 1),
    "min2": ("batch/detect_bnc_valid/yolo11n-bnc.b2-3-4.fp32", "bus.jpg", 3, 900, 340, 0, 0, 4, 2, 1),
    "segment": ("batch/segment/yolo11n-seg.b1-4-4.fp32", "bus.jpg", 4, 640, 640, 128, 128, 4, 1, 0),
    "pose": ("batch/pose/yolo11n-pose.b1-4-4.fp32", "bus.jpg", 4, 640, 640, 128, 128, 4, 1, 0),
    "obb": ("batch/obb/yolo11n-obb.b1-4-4.fp32", "OBB测试飞机场2.bmp", 4, 640, 640, 128, 128, 2, 1, 0),
    "single": ("yolo11n.fp32", "bus.jpg", 1, 1024, 1200, 128, 128, 1, 1, 0),
    "single-person": ("batch/detect_fp16/yolo11n.b1-4-8.fp16", "1people.jpg", 4, 640, 640, 128, 128, 48, 12, 0),
    "crowd-11": ("batch/detect_fp16/yolo11n.b1-4-8.fp16", "11people.jpg", 4, 640, 640, 128, 128, 48, 12, 0),
    "crowd-12": ("batch/detect_fp16/yolo11n.b1-4-8.fp16", "12people.jpg", 4, 640, 640, 128, 128, 48, 12, 0),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gpu_memory():
    try:
        values = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=5,
        ).splitlines()
        return int(values[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def run_case(app, name, output, repetitions):
    manifest, image, batch, tile_w, tile_h, overlap_x, overlap_y, count, calls, pads = CASES[name]
    target = output / name
    source = ROOT / "imgs" / image
    command = [
        str(app), "--image-tiles-smoke", str(ROOT / "models" / (manifest + ".json")),
        str(source), str(target), *map(str, (batch, tile_w, tile_h, overlap_x, overlap_y, repetitions)),
    ]
    idle = gpu_memory()
    readings = []
    with subprocess.Popen(command, cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW) as job:
        deadline = time.monotonic() + 210
        while job.poll() is None:
            if time.monotonic() > deadline:
                job.kill()
                raise TimeoutError(name)
            value = gpu_memory()
            if value is not None:
                readings.append(value)
            time.sleep(.15)
        assert job.returncode == 0, (output / f"{name}.error.txt").read_text(encoding="utf-8")
    report = read(output / f"{name}.json")
    summary = report["tiles"]
    overview = int(summary["usedOverview"])
    min_batch = 4 if name == "fixed4" else 2 if name == "min2" else 1
    overview_padding = (min_batch - 1) * overview
    review_count = summary["reviewRegionCount"]
    review_submissions = [min(summary["tileBatchSize"], review_count - offset)
                          for offset in range(0, review_count, summary["tileBatchSize"])]
    review_padding = sum(max(min_batch - num, 0) for num in review_submissions)
    expected_padding = pads + overview_padding + review_padding
    assert (summary["tileCount"], summary["batchCount"], summary["paddingImages"]) == (
        count, calls + overview + len(review_submissions), expected_padding
    )
    assert summary["submittedImages"] == count + overview + review_count + expected_padding
    assert report["stopAndRetry"] and report["denseObjectsRendered"] == 1001
    original = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    width, height = original.shape[1], original.shape[0]
    object_lists = []
    for mode in ("whole", "tiles"):
        png = cv2.imdecode(np.fromfile(output / f"{name}-{mode}.png", dtype=np.uint8), cv2.IMREAD_COLOR)
        data = read(output / f"{name}-{mode}.png.json")
        assert png.shape == original.shape
        assert data["schemaVersion"] == 2 and data["processedFrames"] == 1 and not data["includesMasks"]
        assert (data["encodedWidth"], data["encodedHeight"]) == (width, height)
        assert (data.get("imageTiling") == summary) if mode == "tiles" else "imageTiling" not in data
        objects = data["frames"][0]["prediction"]["objects"]
        assert objects and not np.array_equal(png, original)
        for obj in objects:
            assert math.isfinite(obj["centerX"]) and math.isfinite(obj["centerY"]) and "mask" not in obj
            if name != "obb":
                assert 0 <= obj["centerX"] <= width and 0 <= obj["centerY"] <= height
            for point in obj["keypoints"]:
                assert 0 <= point["x"] <= width and 0 <= point["y"] <= height
        object_lists.append(objects)
    if name == "single":
        assert object_lists[0] == object_lists[1]
    if name == "single-person":
        assert summary["usedOverview"] and summary["reconciledLargeObjects"] == 1
        assert summary["absorbedFragments"] >= 4
        (person,) = (obj for obj in object_lists[1] if obj["label"] == "person" and obj["height"] >= 160)
        assert person["label"] == "person" and person["height"] > 1600 and person["width"] > 700
    report["wholeObjects"], report["tileObjects"] = map(len, object_lists)
    report["gpuIdleMiB"], report["gpuPeakSampleMiB"] = idle, max(readings, default=None)
    for mode in ("baseline", "sliced"):
        report[f"{mode}P50Ms"], report[f"{mode}P95Ms"] = np.percentile(report[mode + "Ms"], [50, 95]).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=["Debug", "Release"], default="Release")
    parser.add_argument("--repetitions", type=int, default=12)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or ROOT / "artifacts" / "image-tiles" / args.configuration.lower()).resolve()
    output.mkdir(parents=True, exist_ok=True)
    app = ROOT / "src" / "VisionWpf" / "bin" / args.configuration / "net8.0-windows" / "VisionStudio.exe"
    results = {}
    for name in args.cases:
        results[name] = run_case(app, name, output, args.repetitions if name in ("detect", "single-person") else 1)
        print(name, results[name]["tiles"], flush=True)
    (output / "verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
