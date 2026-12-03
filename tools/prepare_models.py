"""从 raw ONNX 生成模型说明 JSON 和纯 TensorRT plan；源 ONNX 保持不变。

用装有 TensorRT/ONNX 的 Python 离线运行。TensorRT 11 使用强类型网络，
因此 FP16 必须通过 precision.py 显式改写内部图，不能仅打开旧 builder FP16 标志。
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deps/python"))
import onnx


# 保留历史导入入口：验证脚本和外部工具仍可 from prepare_models import model_contract。
from model_contract import metadata_literal, model_contract
from engine_builder import build_plan


# 组织契约提取、精度转换、profile 构建和 engine 验证；输出 JSON 与本次 plan 哈希配对。
def main():
    """每个源模型独立构建；成功写 plan 后再写包含其 SHA256 的运行 JSON。"""
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--output", type=Path, default=ROOT / "models")
    p.add_argument("--workspace-mib", type=int, default=1024)
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--batch-min", type=int, help="动态模型的最小 batch，默认 1")
    p.add_argument("--batch-opt", type=int)
    p.add_argument("--batch-max", type=int)
    args = p.parse_args()
    if args.workspace_mib <= 0:
        p.error("--workspace-mib must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.metadata_only:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
    for path in args.sources:
        model, contract = model_contract(path, args.batch_min, args.batch_opt, args.batch_max)
        batch = contract["batch"]
        suffix = (
            f".b{batch['min']}-{batch['opt']}-{batch['max']}"
            if batch["dynamic"]
            else f".b{batch['max']}" if batch["max"] != 1 else ""
        )
        stem = f"{path.stem}{suffix}.{args.precision}"
        engine_path = args.output / f"{stem}.engine"
        contract["engine"] = engine_path.name
        contract["precision"] = args.precision
        if args.metadata_only:
            # 检查模式不得覆盖已有可部署的 JSON：预览不含 engine 哈希，不能供 SDK 初始化。
            preview = args.output / "metadata" / f"{stem}.json"
            preview.parent.mkdir(parents=True, exist_ok=True)
            preview.write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Contract preview only (not deployable): {preview}", flush=True)
            continue
        if args.precision == "fp16":
            from precision import mixed_precision

            modules = [
                int(m.group(1)) for node in model.graph.node if (m := re.search(r"/model\.(\d+)/", node.name))
            ]
            if not modules:
                raise ValueError(
                    "Cannot identify the YOLO task head for the mixed precision policy; supply an FP32 engine."
                )
            head = max(modules)
            protected = [node.name for node in model.graph.node if f"/model.{head}/" in node.name]
            model = mixed_precision(model, protected)
            contract["precisionPolicy"] = (
                f"FP16 backbone; FP32 task head /model.{head}/ ({len(protected)} nodes)"
            )
        # 保存精确构建图，以便数值测试能比较 engine 实际优化前的输入模型。
        build_onnx = args.output / f"{stem}.onnx"
        onnx.save(model, str(build_onnx))
        start = time.perf_counter()
        plan_bytes = build_plan(model, contract, args.workspace_mib, trt, logger, path)
        # Builder 释放后再执行，避免构建工作区与验证 context 同时占用显存。
        # 发布前遍历所有合法 B，捕获构建成功但某个形状的 tactic 无法执行的情况。
        from check_engine import verify_engine

        contract["batchValidation"] = verify_engine(plan_bytes, trt, logger, batch, contract["inputName"])
        temp = engine_path.with_suffix(".engine.tmp")
        temp.write_bytes(plan_bytes)
        temp.replace(engine_path)
        contract.update(
            tensorRtVersion=trt.__version__,
            buildSeconds=time.perf_counter() - start,
            engineSha256=hashlib.sha256(engine_path.read_bytes()).hexdigest(),
        )
        (args.output / f"{stem}.json").write_text(
            json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            json.dumps(
                {"model": stem, "seconds": contract["buildSeconds"], "bytes": engine_path.stat().st_size}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
