"""真实批量模型回归：SDK 结果、独立 ORT/前处理参考、WPF 尾批。GPU 操作串行。

先构建 Debug/Release，并按 docs/10 准备 models/batch 下的验收模型。
这些模型是 YOLO11 五任务动态 1..4，检测固定 4、FP16 动态 1..8、BNC 动态 2..4。
输出与早期 batch=1 基线分开，避免覆盖历史验收证据。
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "deps/python"), str(ROOT / "tools")]
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "artifacts")
os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics.data.augment import LetterBox, classify_transforms
from validate_numerics import tensor_files

parser = argparse.ArgumentParser()
parser.add_argument("--skip-ui", action="store_true")
parser.add_argument("--benchmark", action="store_true")
args = parser.parse_args()
# 指定输出目录可复用同一回归，避免新结果覆盖历史验收证据。
output = Path(os.environ.get("VISION_TEST_OUTPUT", ROOT / "artifacts/batch-20261013"))
output.mkdir(parents=True, exist_ok=True)
media = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
report = {"models": [], "videos": []}
reference = ROOT / "models/batch/detect/yolo11n.b1-4-4.fp32.json"
for name in ("detect", "classify", "segment", "pose", "obb", "detect_fixed", "detect_fp16", "detect_bnc"):
    folder = "detect_bnc_valid" if name == "detect_bnc" else name
    (manifest,) = (ROOT / "models/batch" / folder).glob("*.json")
    contract = json.loads(manifest.read_text(encoding="utf-8"))
    case = output / name
    command = [
        str(ROOT / "tests/BatchHarness/bin/Release/net8.0-windows/BatchHarness.exe"),
        str(ROOT),
        str(manifest),
        str(case),
    ]
    if contract["batch"]["min"] > 1:
        command += ["--reference", str(reference)]
    if args.benchmark and name in ("detect", "detect_fp16", "detect_fixed"):
        command += ["--benchmark"]
    subprocess.run(command, cwd=ROOT, check=True, timeout=180)
    checks = json.loads((case / "report.json").read_text(encoding="utf-8"))
    count = contract["batch"]["max"]
    tensors = tensor_files(case / f"tensors-b{count}")
    tensor = tensors[contract["inputName"]]
    assert tensor.shape == (count, 3, contract["height"], contract["width"])

    # 使用与 Harness 相同的原始图片/几何；参考来自上游 Ultralytics，而不是复制 C++ 前处理。
    filename = {"classify": "分类测试香蕉.bmp", "obb": "OBB测试飞机场2.bmp"}.get(contract["task"], "bus.jpg")
    original = cv2.imdecode(np.fromfile(media / filename, np.uint8), cv2.IMREAD_COLOR)
    images = [original, cv2.resize(original, (453, 317)), np.zeros((223, 349, 3), np.uint8), original]
    pre = []
    for index in range(count):
        image = images[index % 4]
        if contract["task"] == "classify":
            expected = classify_transforms(size=contract["height"])(
                Image.fromarray(image[:, :, ::-1])
            ).numpy()
        else:
            expected = LetterBox(new_shape=(contract["height"], contract["width"]), auto=False)(image=image)
            expected = expected[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255
        error = float(np.abs(expected - tensor[index]).max())
        assert error <= 1.01 / 255, (name, index, error)
        pre.append(error)

    # 按最大 B 执行独立 CPU ONNX Runtime，确认整批输入/输出形状和各样本切片。
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(manifest.with_suffix(".onnx")), options, providers=["CPUExecutionProvider"]
    )
    expected_outputs = session.run(None, {session.get_inputs()[0].name: tensor})
    raw = []
    for expected, info in zip(expected_outputs, session.get_outputs()):
        actual = tensors[info.name]
        assert actual.shape == expected.shape and actual.shape[0] == count
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        difference = np.abs(expected - actual)
        metrics = {
            "name": info.name,
            "maxAbs": float(difference.max()),
            "meanAbs": float(difference.mean()),
            "p99Abs": float(np.quantile(difference, 0.99)),
        }
        # FP16 的卷积实现与 CPU 参考可有舍入差异；同时依赖 Harness 的最终框/分数/mask 门槛。
        mean_limit, p99_limit = (0.025, 0.25) if contract["precision"] == "fp16" else (0.002, 0.02)
        assert metrics["meanAbs"] <= mean_limit and metrics["p99Abs"] <= p99_limit, (name, metrics)
        raw.append(metrics)
    report["models"].append({"name": name, **checks, "preprocessMaxAbsByImage": pre, "rawOutputs": raw})
    print(f"ORT batch reference passed: {name} B={count}", flush=True)
    del session

if not args.skip_ui:
    # 61 帧无法被 4 整除：动态 B 最后为 1；固定 B 和动态 min=2 分别补到 4、2。
    for config, name, batch, last in (
        ("Release", "detect", 4, 1),
        ("Debug", "detect", 3, 1),
        ("Release", "detect_fixed", 4, 4),
        ("Release", "detect_bnc", 4, 2),
    ):
        folder = "detect_bnc_valid" if name == "detect_bnc" else name
        (manifest,) = (ROOT / "models/batch" / folder).glob("*.json")
        screenshot = output / f"video-{config}-{name}-b{batch}.png"
        app = ROOT / f"src/VisionWpf/bin/{config}/net8.0-windows/VisionStudio.exe"
        subprocess.run(
            [
                str(app),
                "--video-smoke",
                str(manifest),
                str(media / "测试.mp4"),
                str(screenshot),
                str(batch),
                "61",
            ],
            check=True,
            cwd=ROOT,
            timeout=180,
        )
        stats = json.loads(Path(str(screenshot) + ".fps.json").read_text(encoding="utf-8"))
        assert stats["VideoFrames"] == 61 and stats["VideoBatches"] == (61 + batch - 1) // batch, stats
        assert stats["LastBatchSize"] == last and stats["SelectedBatchSize"] == batch, stats
        assert stats["VideoAverageFps"] > 0 and "有效 1 张" in stats["BatchTimingText"], stats
        report["videos"].append({"configuration": config, "model": name, **stats})
        print(f"WPF tail passed: {config} {name}", flush=True)

report["passed"] = True
(output / "batch-checks.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print("All batch checks passed.")
