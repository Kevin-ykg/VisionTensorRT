"""实际 WPF/GPU 图片视频保存回归。逐个运行以免 GPU 并发影响，输出独立验收目录。"""

import hashlib
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
OUTPUT = Path(os.environ.get("VISION_TEST_OUTPUT", ROOT / "artifacts/json-export-20261014"))
OUTPUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "artifacts/result-cache"
# 用户此前会话/异常退出的缓存不是本次回归拥有的文件，只检查新建会话是否清理。
existing_cache = set(CACHE.iterdir()) if CACHE.exists() else set()
CASES = [
    ("detect", "batch/detect_fp16/yolo11n.b1-4-8.fp16", "bus.jpg"),
    ("classify", "yolo11n-cls.fp32", "分类测试香蕉.bmp"),
    ("segment", "yolo11n-seg.fp32", "bus.jpg"),
    ("pose", "yolo11n-pose.fp32", "bus.jpg"),
    ("obb", "yolo11n-obb.fp32", "OBB测试飞机场2.bmp"),
]
report = {"images": [], "videos": []}


# 等待真实 WPF 子进程完成，检查退出码和日志；每次串行占用 GPU，避免互相干扰。
def run(app, flag, manifest, source, screenshot, *extra):
    with (Path(str(screenshot) + ".log")).open("w", encoding="utf-8") as log:
        p = subprocess.run(
            [str(app), flag, str(manifest), str(source), str(screenshot), *map(str, extra)],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=150,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    if p.returncode:
        error = Path(str(screenshot) + ".error.txt")
        raise AssertionError(error.read_text(encoding="utf-8") if error.exists() else p.returncode)
    return json.loads(Path(str(screenshot) + ".checks.json").read_text(encoding="utf-8"))


# 从真实测试视频解码 13 帧，构造短片以覆盖“自然结束”而非只有帧数上限退出。
clip = OUTPUT / "完整13帧测试输入.mp4"
capture = cv2.VideoCapture(str(MEDIA / "测试.mp4"))
assert capture.isOpened()
fps = capture.get(cv2.CAP_PROP_FPS)
writer = None
for index in range(13):
    ok, frame = capture.read()
    assert ok
    if writer is None:
        writer = cv2.VideoWriter(
            str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0])
        )
        assert writer.isOpened()
    writer.write(frame)
writer.release()
capture.release()

for config in ("Debug", "Release"):
    app = ROOT / f"src/VisionWpf/bin/{config}/net8.0-windows/VisionStudio.exe"
    # 每个任务至少一例；Release 再覆盖默认检测模型和含掩膜的大 JSON。
    for task, manifest, name in CASES if config == "Debug" else [CASES[0], CASES[2]]:
        shot = OUTPUT / f"{config.lower()}-{task}.png"
        stats = run(app, "--save-smoke", ROOT / f"models/{manifest}.json", MEDIA / name, shot)
        output = Path(stats["destination"])
        json_text = Path(str(output) + ".json").read_text(encoding="utf-8")
        data = json.loads(json_text)
        assert '\n  "schemaVersion"' in json_text and data["schemaVersion"] == 2
        assert not data["includesMasks"] and "maskEncoding" not in data
        source_image = cv2.imdecode(np.fromfile(str(MEDIA / name), dtype=np.uint8), cv2.IMREAD_COLOR)
        annotated = cv2.imdecode(np.fromfile(str(output), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert annotated.shape == source_image.shape
        assert not np.array_equal(annotated, source_image), "标注图应包含可见结果"
        assert (
            data["model"]["task"] == task
            and data["processedFrames"] == 1
            and data["completion"] == "completed"
        )
        objects = data["frames"][0]["prediction"]["objects"]
        assert objects
        assert all("mask" not in obj for obj in objects)
        if task == "segment":
            # 新格式只改变结构化导出；原先通过验收的分割标注 PNG 必须逐像素相同。
            previous_path = ROOT / "artifacts/view-save-20261014" / f"{config.lower()}-segment.png.result.png"
            previous = cv2.imdecode(np.fromfile(str(previous_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            assert np.array_equal(annotated, previous), "省略 JSON 掩膜不得改变可视化分割区域"
        if task == "pose":
            assert all(len(obj["keypoints"]) == 17 for obj in objects)
        report["images"].append(
            {
                "configuration": config,
                "task": task,
                "objects": len(objects),
                "size": list(annotated.shape[:2]),
                **stats,
            }
        )
        print(f"{config} {task}: PNG/JSON/viewport passed", flush=True)

    for name, flag, manifest, source, limit, expected, completion in [
        (
            "dynamic",
            "--video-save-smoke",
            "batch/detect_fp16/yolo11n.b1-4-8.fp16",
            MEDIA / "测试.mp4",
            61,
            61,
            "limited",
        ),
        (
            "fixed-tail",
            "--video-save-smoke",
            "batch/detect_fixed/yolo11n.b4.fp32",
            MEDIA / "测试.mp4",
            61,
            61,
            "limited",
        ),
        (
            "stop",
            "--stop-save-smoke",
            "batch/detect_fp16/yolo11n.b1-4-8.fp16",
            MEDIA / "测试.mp4",
            7,
            7,
            "stopped",
        ),
        (
            "complete",
            "--video-save-smoke",
            "batch/detect_fp16/yolo11n.b1-4-8.fp16",
            clip,
            1000,
            13,
            "completed",
        ),
    ]:
        shot = OUTPUT / f"{config.lower()}-video-{name}.png"
        stats = run(app, flag, ROOT / f"models/{manifest}.json", source, shot, 4, limit)
        output = Path(stats["destination"])
        json_text = Path(str(output) + ".json").read_text(encoding="utf-8")
        data = json.loads(json_text)
        assert '\n  "schemaVersion"' in json_text and data["schemaVersion"] == 2
        assert all("mask" not in obj for f in data["frames"] for obj in f["prediction"]["objects"])
        cap = cv2.VideoCapture(str(output))
        assert cap.isOpened()
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape[1] == data["encodedWidth"] and frame.shape[0] == data["encodedHeight"]
            count += 1
        assert count == expected == stats["VideoFrames"] == data["processedFrames"] == len(data["frames"])
        assert abs(cap.get(cv2.CAP_PROP_FPS) - data["playbackFps"]) < 0.01
        assert abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 0.01
        cap.release()
        assert data["completion"] == completion and stats["VideoAverageFps"] > 0
        assert [f["frameIndex"] for f in data["frames"]] == list(range(expected))
        if name == "fixed-tail":
            assert data["frames"][-1]["submittedBatch"] == 4 and data["frames"][-1]["validImages"] == 1
        if name == "dynamic":
            assert data["frames"][-1]["submittedBatch"] == 1
        report["videos"].append(
            {"configuration": config, "case": name, "completion": completion, "decodedFrames": count, **stats}
        )
        print(f"{config} {name}: MP4 {count} frames + JSON passed", flush=True)

original = json.loads((ROOT / "artifacts/original-files.sha256.json").read_text(encoding="utf-8"))
for path, digest in original.items():
    assert hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest() == digest, path
snapshot = json.loads(
    (ROOT / "artifacts/refactor-baseline-20261013/snapshot.json").read_text(encoding="utf-8")
)
assert (
    hashlib.sha256((ROOT / "native/VisionNative.vcxproj.user").read_bytes()).hexdigest()
    == snapshot["native\\VisionNative.vcxproj.user"]
)
assert not (set(CACHE.iterdir()) - existing_cache), "正常退出不应遗留本次回归新建的会话缓存"
report.update(
    passed=True,
    originalFilesUnchanged=len(original),
    cacheCleaned=True,
    existingCacheDirectoriesPreserved=len(existing_cache),
    userDebugSettingsUnchanged=True,
)
(OUTPUT / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print("All view/save runtime checks passed.")
