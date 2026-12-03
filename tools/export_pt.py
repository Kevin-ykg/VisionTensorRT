"""Offline .pt -> standard ONNX, followed by prepare_models.py for TensorRT.

The checkpoint is copied under this project before exporting, because Ultralytics
writes its ONNX next to the checkpoint. Never writes into the training directory.
"""

import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
# 固定为项目验证过的 Ultralytics 8.3.63；不要误以为会使用环境中任意更新版本。
sys.path.insert(0, str(ROOT / "deps/python"))
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "artifacts")
os.environ["YOLO_AUTOINSTALL"] = "false"


# 离线入口：复制 checkpoint、导出 raw ONNX，并实际验证动态 batch；WPF 运行时只加载 engine。
def main():
    parser = argparse.ArgumentParser(description="加载训练好的 .pt，导出 raw FP32 ONNX")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=ROOT / "models/exported")
    parser.add_argument("--batch", type=int, default=1, help="固定 batch 或动态导出时的示例 batch")
    parser.add_argument("--dynamic-batch", action="store_true", help="仅 batch 维动态，H/W 仍固定")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or args.checkpoint.suffix.lower() != ".pt":
        parser.error("checkpoint must be an existing .pt file")
    if not 0 < args.imgsz <= 8192:
        parser.error("--imgsz must be within 1..8192")
    if not 1 <= args.batch <= 64:
        parser.error("--batch must be within 1..64")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / args.checkpoint.name
    if args.checkpoint.resolve() != target.resolve():
        shutil.copy2(args.checkpoint, target)

    import torch
    from ultralytics import YOLO

    # 8.3.x 使用旧 ONNX 导出路径；在新版 torch 中必须显式关闭 dynamo。
    original_export = torch.onnx.export

    # 包装此次导出调用，只开放 batch 轴并使用 legacy exporter；不把动态 H/W 带入运行时。
    def export_batch_only(*positional, **keywords):
        keywords["dynamo"] = False
        if args.dynamic_batch:
            # Ultralytics dynamic=True 默认也开放 H/W；本项目只开放第 0 维。
            names = keywords.get("input_names", []) + keywords.get("output_names", [])
            keywords["dynamic_axes"] = {name: {0: "batch"} for name in names}
        return original_export(*positional, **keywords)

    torch.onnx.export = export_batch_only
    model = YOLO(str(target))  # 训练权重真正被加载的位置；应用运行时不执行这里。
    path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        batch=args.batch,
        dynamic=args.dynamic_batch,
        half=False,
        opset=17,
        simplify=False,
        device="cpu",
    )
    if args.dynamic_batch:
        # 运行实际图，确认动态 batch 能执行，再把固定的非 batch 输出轴写清楚。
        # 只改 ValueInfo，不把固定 batch=1 的图伪装成动态图；算子图由上面的动态导出产生。
        import numpy as np
        import onnx
        import onnxruntime as ort

        graph = onnx.load(path)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        shape = session.get_inputs()[0].shape
        outputs = session.run(
            None, {session.get_inputs()[0].name: np.zeros([args.batch, *shape[1:]], dtype=np.float32)}
        )
        for tensor, output in zip(graph.graph.output, outputs):
            for axis, dimension in enumerate(output.shape):
                field = tensor.type.tensor_type.shape.dim[axis]
                if axis == 0:
                    field.dim_param = "batch"
                else:
                    field.dim_value = dimension
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        # 以不同于示例的 batch 再执行一次，捕获被常量 reshape 锁死的导出图。
        other = 1 if args.batch != 1 else 2
        checked = session.run(
            None, {session.get_inputs()[0].name: np.zeros([other, *shape[1:]], dtype=np.float32)}
        )
        if any(tensor.shape[0] != other for tensor in checked):
            raise ValueError("Exported graph does not preserve dynamic batch")
    # 8.3.63 的此导出路径保留 raw head；新版 nms/end2end 参数语义不可直接照搬。
    print(Path(path).resolve())


if __name__ == "__main__":
    main()
