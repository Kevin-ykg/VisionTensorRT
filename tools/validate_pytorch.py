"""Validate the supplied .pt checkpoint against its exported ONNX and native TRT dump."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deps/python"))
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "artifacts")
import numpy as np
import torch
import onnxruntime as ort
from ultralytics import YOLO

torch.set_num_threads(4)
folder = ROOT / "artifacts/validation/yolo11n-standard.fp32-bus"
dumps = {}
for p in folder.glob("tensor-*.txt"):
    lines = p.read_text().splitlines()
    shape = [int(x) for x in lines[1].split()]
    dumps[lines[0]] = np.fromfile(p.with_suffix(".f32"), np.float32).reshape(shape)
model = YOLO(str(ROOT / "models/exported/yolo11n.pt")).model.eval()
with torch.inference_mode():
    prediction = model(torch.from_numpy(dumps["images"]))
    if isinstance(prediction, tuple):
        prediction = prediction[0]
    prediction = prediction.numpy()
session = ort.InferenceSession(
    str(ROOT / "models/exported/yolo11n-standard.onnx"), providers=["CPUExecutionProvider"]
)
onnx = session.run(None, {"images": dumps["images"]})[0]
trt = dumps["output0"]


# 把原始 PyTorch 路径与 native 导出结果对齐，检查标准 ONNX 路径的语义和数值。
def compare(a, b):
    diff = np.abs(a - b)
    return {
        "maxAbs": float(diff.max()),
        "meanAbs": float(diff.mean()),
        "allclose": bool(np.allclose(a, b, rtol=0.001, atol=0.01)),
    }


report = {
    "layout": "BCN",
    "PyTorchVsOnnx": compare(prediction, onnx),
    "PyTorchVsTensorRT": compare(prediction, trt),
}
report["passed"] = report["PyTorchVsOnnx"]["allclose"] and report["PyTorchVsTensorRT"]["allclose"]
(ROOT / "artifacts/pytorch-validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
sys.exit(0 if report["passed"] else 1)
