"""Independent ORT CPU + upstream Ultralytics validation of native tensor dumps/results.

Inference receives exactly the normalized tensor dumped by the native SDK, isolating
engine/decode correctness. Preprocessing is compared separately with the reference.
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deps/python"))
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "artifacts")
import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics.utils import ops
from ultralytics.data.augment import LetterBox, classify_transforms
from PIL import Image


# 按张量元数据还原 f32 的名称与形状，避免依赖 TensorRT 输出枚举顺序。
def tensor_files(folder):
    result = {}
    for meta in folder.glob("tensor-*.txt"):
        lines = meta.read_text().splitlines()
        shape = [int(x) for x in lines[1].split()]
        result[lines[0]] = np.fromfile(meta.with_suffix(".f32"), np.float32).reshape(shape)
    return result


# 使用独立 ONNX/后处理参考比较 GPU 中间量和最终对象，覆盖框、关键点及掩膜。
def validate(folder, sessions):
    report = json.loads((folder / "result.json").read_text())
    contract = json.loads(
        (ROOT / "models" / f"{report['Model']}.{report['Precision']}.json").read_text(encoding="utf-8")
    )
    model_path = contract["sourceOnnx"]
    if model_path not in sessions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sessions[model_path] = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    session = sessions[model_path]
    dumps = tensor_files(folder)
    tensor = dumps[contract["inputName"]]
    reference = session.run(None, {session.get_inputs()[0].name: tensor})
    raw = []
    for ref, info in zip(reference, session.get_outputs()):
        got = dumps[info.name]
        diff = np.abs(ref - got)
        raw.append(
            {
                "name": info.name,
                "maxAbs": float(diff.max()),
                "meanAbs": float(diff.mean()),
                "p99Abs": float(np.quantile(diff, 0.99)),
            }
        )
    task = contract["task"]
    ih, iw = contract["height"], contract["width"]
    image = cv2.imdecode(np.fromfile(folder / "input.png", np.uint8), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    gain = min(iw / w, ih / h)
    rw, rh = round(w * gain), round(h * gain)
    left, top = (iw - rw) // 2, (ih - rh) // 2
    if task == "classify":
        official = classify_transforms(size=ih)(Image.fromarray(image[:, :, ::-1])).numpy()[None]
    else:
        official = (
            LetterBox(new_shape=(ih, iw), auto=False)(image=image)[:, :, ::-1]
            .transpose(2, 0, 1)[None]
            .astype(np.float32)
            / 255
        )
    input_delta = np.abs(official - tensor)
    preprocess = {
        "reference": "PIL/torchvision" if task == "classify" else "Ultralytics LetterBox / OpenCV",
        "maxAbs": float(input_delta.max()),
        "meanAbs": float(input_delta.mean()),
    }
    errors = []
    metrics = []
    got = report["Objects"]
    if task == "classify":
        scores = reference[0][0]
        indices = np.argsort(-scores)[:5]
        indices = indices[scores[indices] >= 0.01]
        if [x["ClassId"] for x in got] != indices.tolist():
            errors.append("classification top-5 mismatch")
        score_error = max([abs(x["Confidence"] - float(scores[x["ClassId"]])) for x in got] or [0])
        if score_error > 0.025:
            errors.append("classification score error > .025")
        metrics.append({"top5": indices.tolist(), "maxScoreError": score_error})
        # Separately test real export-time classification preprocessing, not just same-input logits.
        official_scores = session.run(None, {session.get_inputs()[0].name: official})[0][0]
        preprocess["referenceTop1"] = int(np.argmax(official_scores))
        preprocess["nativeTop1"] = got[0]["ClassId"] if got else None
        if preprocess["referenceTop1"] != preprocess["nativeTop1"]:
            errors.append("classification reference preprocessing changes top-1")
    else:
        prediction = reference[0].copy()
        if contract["layout"] == "BNC":
            prediction = prediction.transpose(0, 2, 1).copy()
        selected = ops.non_max_suppression(
            torch.from_numpy(prediction),
            0.25,
            0.45,
            nc=len(contract["labels"]),
            max_det=100,
            rotated=task == "obb",
        )[0]
        if task != "obb":
            ops.scale_boxes((ih, iw), selected[:, :4], (h, w), ratio_pad=((gain, gain), (left, top)))
        else:
            selected[:, 0] = (selected[:, 0] - left) / gain
            selected[:, 1] = (selected[:, 1] - top) / gain
            selected[:, 2:4] /= gain
        if len(selected) != len(got):
            errors.append(f"result count {len(got)} != reference {len(selected)}")
        used = set()
        mask_reference = None
        if task == "segment" and len(selected):
            mask_reference = ops.process_mask_native(
                torch.from_numpy(reference[1][0]), selected[:, 6:], selected[:, :4], (h, w)
            ).numpy()
        for obj in got:
            best = (-1.0, None)
            for j, row in enumerate(selected):
                if j in used or int(row[5]) != obj["ClassId"]:
                    continue
                if task == "obb":
                    a = torch.tensor(
                        [[obj["CenterX"], obj["CenterY"], obj["Width"], obj["Height"], obj["Angle"]]]
                    )
                    b = torch.tensor(
                        [[float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[-1])]]
                    )
                    overlap = float(ops.batch_probiou(a, b)[0, 0])
                else:
                    box = np.array(
                        [
                            obj["CenterX"] - obj["Width"] / 2,
                            obj["CenterY"] - obj["Height"] / 2,
                            obj["CenterX"] + obj["Width"] / 2,
                            obj["CenterY"] + obj["Height"] / 2,
                        ]
                    )
                    rb = row[:4].numpy()
                    inter = np.maximum(0, np.minimum(box[2:], rb[2:]) - np.maximum(box[:2], rb[:2])).prod()
                    union = np.prod(box[2:] - box[:2]) + np.prod(rb[2:] - rb[:2]) - inter
                    overlap = float(inter / max(union, 1e-8))
                if overlap > best[0]:
                    best = (overlap, j)
            overlap, j = best
            if j is None:
                errors.append(f"unmatched class {obj['ClassId']}")
                continue
            used.add(j)
            row = selected[j]
            entry = {
                "class": obj["ClassId"],
                "overlap": overlap,
                "scoreError": abs(obj["Confidence"] - float(row[4])),
            }
            if overlap < 0.97:
                errors.append(f"box overlap {overlap:.6f} < .97")
            if entry["scoreError"] > 0.025:
                errors.append("score error > .025")
            if task == "pose":
                kp = row[6:].reshape(contract["keypointCount"], contract["keypointDimensions"]).clone()
                ops.scale_coords((ih, iw), kp, (h, w), ratio_pad=((gain, gain), (left, top)))
                points = np.array([[p["X"], p["Y"], p["Confidence"]] for p in obj["Keypoints"]])
                visible = kp[:, 2].numpy() > 0.5 if kp.shape[1] == 3 else np.ones(len(kp), bool)
                error = float(
                    np.linalg.norm(points[visible, :2] - kp.numpy()[visible, :2], axis=1).max(initial=0)
                )
                entry["keypointMaxPx"] = error
                if error > 2:
                    errors.append(f"keypoint error {error:.4f} > 2px")
            if task == "segment":
                native = np.zeros((h, w), bool)
                m = obj["Mask"]
                if m:
                    mask = cv2.imdecode(np.fromfile(folder / m["File"], np.uint8), cv2.IMREAD_GRAYSCALE) > 0
                    native[m["Y"] : m["Y"] + m["Height"], m["X"] : m["X"] + m["Width"]] = mask
                ref = mask_reference[j] > 0
                union = np.logical_or(native, ref).sum()
                miou = float(np.logical_and(native, ref).sum() / max(union, 1))
                entry["maskIoU"] = miou
                if miou < 0.97:
                    errors.append(f"mask IoU {miou:.6f} < .97")
            metrics.append(entry)
    if preprocess["maxAbs"] > 1.01 / 255:
        errors.append("preprocessing differs by more than one intensity level")
    result = {
        "case": folder.name,
        "passed": not errors,
        "errors": errors,
        "rawOutputs": raw,
        "preprocessing": preprocess,
        "results": metrics,
    }
    (folder / "numerics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"case": folder.name, "passed": not errors, "errors": errors, "raw": raw, "input": preprocess}
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_args()
    folders = args.folders or sorted((ROOT / "artifacts/validation").glob("*"))
    sessions = {}
    results = [validate(f, sessions) for f in folders if (f / "result.json").exists()]
    (ROOT / "artifacts/numerical-validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    sys.exit(0 if results and all(x["passed"] for x in results) else 1)
