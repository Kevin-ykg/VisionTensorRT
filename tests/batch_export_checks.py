"""批量导出契约的 CPU 边界检查；真实动态算子图的数值测试在 batch_checks.py。"""

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_models import model_contract
import onnx

source = ROOT / "models/batch/detect/exported/yolo11n.onnx"
checks = []
with tempfile.TemporaryDirectory(dir=ROOT / "artifacts", prefix="batch-contract-") as temporary:
    path = Path(temporary) / "model.onnx"

    # 在临时 ONNX 副本上修改契约字段，调用 model_contract 并核验预期接受/拒绝状态。
    def run(mutate=None, profile=(1, 4, 8), reject=False):
        graph = onnx.load(source)
        if mutate:
            mutate(graph)
        onnx.save(graph, path)
        try:
            _, contract = model_contract(path, *profile)
        except ValueError as error:
            assert reject, error
            checks.append({"rejected": str(error)})
        else:
            assert not reject
            checks.append({"batch": contract["batch"], "schemaVersion": contract["schemaVersion"]})

    run()
    run(profile=(2, 3, 4))
    run(profile=(None, 4, 8))
    for profile in ((None, None, None), (0, 4, 8), (1, 9, 8), (2, 1, 4), (1, 4, 65)):
        run(profile=profile, reject=True)
    run(lambda g: setattr(g.graph.input[0].type.tensor_type.shape.dim[2], "dim_param", "height"), reject=True)
    run(
        lambda g: setattr(g.graph.output[0].type.tensor_type.shape.dim[2], "dim_param", "anchors"),
        reject=True,
    )
    run(lambda g: setattr(g.graph.output[0].type.tensor_type.shape.dim[0], "dim_value", 1), reject=True)

    # 生成固定 B 的测试图，验证静态图不能仅靠 profile 参数变为动态模型。
    def fixed(graph):
        for tensor in [*graph.graph.input, *graph.graph.output]:
            tensor.type.tensor_type.shape.dim[0].dim_value = 4

    run(fixed, profile=(None, None, None))
    run(fixed, profile=(4, 4, 4))
    run(fixed, profile=(1, 4, 4), reject=True)
    run(fixed, profile=(None, 8, 8), reject=True)

output = ROOT / "artifacts/batch-20261013/export-checks.json"
output.write_text(
    json.dumps({"passed": True, "count": len(checks), "checks": checks}, indent=2), encoding="utf-8"
)
print(f"Batch export boundary checks passed: {len(checks)}")
