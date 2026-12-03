"""ONNX 元数据和形状契约检查；不构建 engine，不写文件，可单独用于 CPU 验证。"""

import ast
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deps/python"))
import onnx


def metadata_literal(metadata, key, default=None):
    """Ultralytics 把 names/args 等写成 Python 字面量；缺失或损坏时给出字段名。"""
    value = metadata.get(key, default)
    if value is None:
        raise ValueError(f"Missing ONNX metadata: {key}")
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError) as error:
        raise ValueError(f"Invalid ONNX metadata: {key}") from error


def model_contract(path, batch_min=None, batch_opt=None, batch_max=None):
    """从 ONNX 本身提取契约，拒绝当前 C++ 无法解释的形状和已知 end-to-end 导出。

    形状检查不是语义证明：自定义网络仍须确认输出是 raw head（cx,cy,w,h + 类别概率）。
    JSON 不是用户手工猜测维度的配置文件，应始终与同次生成的 engine 配套交付。
    """
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    meta = {x.key: x.value for x in m.metadata_props}

    def dims(tensor):
        # dim_param（动态维）在 dim_value 中为 0；只允许第 0 维出现符号值。
        return [dimension.dim_value for dimension in tensor.type.tensor_type.shape.dim]

    if len(m.graph.input) != 1:
        raise ValueError("Exactly one image input is required.")
    shape = dims(m.graph.input[0])
    if len(shape) != 4 or shape[1] != 3 or min(shape[1:]) <= 0 or max(shape[2:]) > 8192:
        raise ValueError("Requires [B,3,H,W] RGB input with fixed H/W; only B may be dynamic.")
    dynamic_batch = bool(m.graph.input[0].type.tensor_type.shape.dim[0].dim_param)
    if dynamic_batch:
        batch_min = 1 if batch_min is None else batch_min
        if batch_opt is None or batch_max is None:
            raise ValueError("Dynamic batch requires --batch-opt and --batch-max (and optional --batch-min)")
        if not 1 <= batch_min <= batch_opt <= batch_max <= 64:
            raise ValueError("Batch profile must satisfy 1 <= min <= opt <= max <= 64")
        batch = {"min": batch_min, "opt": batch_opt, "max": batch_max, "dynamic": True}
    else:
        if not 1 <= shape[0] <= 64:
            raise ValueError("Fixed batch must be within 1..64")
        if any(value is not None and value != shape[0] for value in (batch_min, batch_opt, batch_max)):
            raise ValueError("A static ONNX cannot change batch via builder flags; export it again")
        batch = {"min": shape[0], "opt": shape[0], "max": shape[0], "dynamic": False}
    task = meta.get("task", "")
    if task not in ["detect", "classify", "segment", "pose", "obb"]:
        raise ValueError(f"Missing or unsupported ONNX task metadata: {task}")
    if task == "classify" and shape[2] != shape[3]:
        raise ValueError(
            "Classification currently requires a square input and the default Ultralytics transform."
        )
    if m.graph.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError("Export ONNX with FP32 I/O; mixed precision is applied to internal layers later.")
    if len(m.graph.output) != (2 if task == "segment" else 1):
        raise ValueError("Unexpected task output count")
    # 不能把 [1,N,6] 的最终检测框误当成双类别 raw head。
    # 检查官方导出参数及已知 NMS 算子；第三方自定义算子仍需人工核对语义。
    export_args = metadata_literal(meta, "args", "{}")
    if not isinstance(export_args, dict):
        raise ValueError("ONNX args metadata must be a dictionary")
    flags = [
        meta.get("nms", "false"),
        meta.get("end2end", "false"),
        export_args.get("nms", False),
        export_args.get("end2end", False),
    ]
    if any(str(flag).lower() in ("true", "1") for flag in flags) or any(
        "nms" in node.op_type.lower() or node.op_type == "NonMaxSuppression" for node in m.graph.node
    ):
        raise ValueError("Embedded NMS/end-to-end outputs are not supported; export a raw head.")
    # 优先拒绝 NMS/end-to-end，再解释标签与特征轴；不可仅修改 layout 来掩盖输出语义不匹配。
    names = metadata_literal(meta, "names")
    if isinstance(names, dict):
        if any(type(key) is not int for key in names) or set(names) != set(range(len(names))):
            raise ValueError("names class IDs must be contiguous integers starting at zero")
        names = [names[index] for index in range(len(names))]
    if (
        not isinstance(names, (list, tuple))
        or not 0 < len(names) <= 100000
        or any(not isinstance(name, str) or "\0" in name for name in names)
    ):
        raise ValueError("names must contain contiguous class labels without NUL characters")
    outputs = [{"name": x.name, "shape": dims(x)} for x in m.graph.output]
    if any(
        len(output["shape"]) < 2 or output["shape"][0] != shape[0] or min(output["shape"][1:]) <= 0
        for output in outputs
    ):
        raise ValueError("Outputs must preserve input batch and have fixed positive non-batch dimensions")
    if any(x.type.tensor_type.elem_type != onnx.TensorProto.FLOAT for x in m.graph.output):
        raise ValueError("Model outputs must use FP32 I/O")
    kpt = metadata_literal(meta, "kpt_shape", "[0, 0]")
    if not isinstance(kpt, (list, tuple)) or len(kpt) != 2 or any(type(v) is not int for v in kpt):
        raise ValueError("kpt_shape must be [count, dimensions]")
    if task == "pose" and not (0 < kpt[0] <= 512 and kpt[1] in (2, 3)):
        raise ValueError("Pose requires 1..512 keypoints with 2 or 3 dimensions")
    skeleton = metadata_literal(meta, "skeleton", "[]")
    if (
        not skeleton
        and task == "pose"
        and kpt == [17, 3]
        and "coco-pose" in meta.get("description", "").lower()
    ):
        skeleton = [
            [0, 1],
            [0, 2],
            [1, 3],
            [2, 4],
            [5, 6],
            [5, 7],
            [7, 9],
            [6, 8],
            [8, 10],
            [5, 11],
            [6, 12],
            [11, 12],
            [11, 13],
            [13, 15],
            [12, 14],
            [14, 16],
        ]
    if not isinstance(skeleton, (list, tuple)) or any(
        not isinstance(edge, (list, tuple))
        or len(edge) != 2
        or any(type(index) is not int or index < 0 or index >= kpt[0] for index in edge)
        for edge in skeleton
    ):
        raise ValueError("Skeleton indices must be zero-based and within keypoint count")
    if task == "segment":
        proto = outputs[1]["shape"]
        if len(proto) != 4 or not 0 < proto[1] <= 1024:
            raise ValueError("Segmentation requires raw detections then [B,M,H,W] prototypes")
    mask_channels = outputs[1]["shape"][1] if task == "segment" else 0
    # 与 C++ RawHead/具体 Task 保持同一通道语义，不根据更长的一维猜候选轴。
    extra_features = {"segment": mask_channels, "pose": kpt[0] * kpt[1], "obb": 1}.get(task, 0)
    feature_count = 4 + len(names) + extra_features
    if task == "classify":
        layout = "BC"
        if outputs[0]["shape"] != [shape[0], len(names)]:
            raise ValueError("Unsupported classification output")
    else:
        out = outputs[0]["shape"]
        if len(out) != 3:
            raise ValueError("Raw YOLO output expected. Embedded NMS/end-to-end exports are not supported.")
        if (out[1] == feature_count) == (out[2] == feature_count):
            raise ValueError(f"Ambiguous output layout: {out}, features={feature_count}")
        layout = "BCN" if out[1] == feature_count else "BNC"
    return m, {
        "schemaVersion": 2 if dynamic_batch or shape[0] != 1 else 1,
        "batch": batch,
        "name": path.stem,
        "task": task,
        "labels": names,
        "inputName": m.graph.input[0].name,
        "width": shape[3],
        "height": shape[2],
        "layout": layout,
        "outputs": outputs,
        "keypointCount": kpt[0],
        "keypointDimensions": kpt[1],
        "skeleton": skeleton,
        "maskChannels": mask_channels,
        "preprocessing": "center-crop-bilinear" if task == "classify" else "letterbox-bilinear-114",
        "sourceOnnx": str(path.resolve()),
        "sourceSha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "ultralyticsVersion": meta.get("version"),
        "embeddedNms": False,
    }
