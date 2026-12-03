"""导出契约边界回归：构造小型 ONNX，不需要 TensorRT/GPU，不改训练模型。"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_models import model_contract
import onnx
from onnx import TensorProto, helper


# 创建带指定任务元数据的最小 ONNX 测试模型，覆盖契约边界而不训练新权重。
def make_model(
    path, task="detect", shape=None, outputs=None, names=None, metadata=None, dtype=TensorProto.FLOAT
):
    """Constant 输出使形状测试无需真实权重，同时保持 ONNX checker 可验证。"""
    shape = shape or [1, 3, 32, 32]
    outputs = outputs or [[1, 6, 21]]
    nodes, graph_outputs = [], []
    for index, dims in enumerate(outputs):
        count = 1
        for dimension in dims:
            count *= dimension
        name = f"output{index}"
        value = helper.make_tensor(f"values{index}", dtype, dims, [0] * count)
        nodes.append(helper.make_node("Constant", [], [name], value=value))
        graph_outputs.append(helper.make_tensor_value_info(name, dtype, dims))
    graph = helper.make_graph(
        nodes,
        "contract-test",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, shape)],
        graph_outputs,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    meta = {"task": task, "names": repr(names if names is not None else {0: "零件甲", 1: "零件乙"})}
    meta.update(metadata or {})
    helper.set_model_props(model, meta)
    onnx.save(model, path)


checks = []
with tempfile.TemporaryDirectory(prefix="contract-checks-", dir=ROOT / "artifacts") as temporary:
    folder = Path(temporary)
    source = folder / "sample.onnx"
    good = [
        ({}, "BCN"),
        ({"outputs": [[1, 21, 6]]}, "BNC"),
        ({"task": "classify", "outputs": [[1, 2]]}, "BC"),
        ({"task": "segment", "outputs": [[1, 10, 21], [1, 4, 8, 8]]}, "BCN"),
        ({"task": "pose", "outputs": [[1, 12, 21]], "metadata": {"kpt_shape": "[2, 3]"}}, "BCN"),
        ({"task": "obb", "outputs": [[1, 7, 21]]}, "BCN"),
    ]
    for arguments, expected in good:
        make_model(source, **arguments)
        _, contract = model_contract(source)
        assert contract["layout"] == expected, contract
        checks.append({"valid": arguments, "layout": expected})
    bad = [
        {"shape": [2, 3, 32, 32]},
        {"outputs": [[1, 6, 6]]},
        {"outputs": [[1, 7, 21]]},
        {"dtype": TensorProto.FLOAT16},
        {"metadata": {"args": "{'nms': True}"}},
        {"metadata": {"end2end": "True"}},
        {"metadata": {"args": "[]"}},
        {"names": []},
        {"names": [None, "part"]},
        {"names": {1: "part"}},
        {"metadata": {"args": "not a dictionary"}},
        {"task": "segment", "outputs": [[1, 10, 21], [1, 4]]},
        {"task": "pose", "metadata": {"kpt_shape": "[17, 4]"}},
        {"task": "pose", "metadata": {"kpt_shape": "None"}},
        {"metadata": {"skeleton": "[None]"}},
        {"task": "classify", "shape": [1, 3, 32, 64], "outputs": [[1, 2]]},
    ]
    for arguments in bad:
        make_model(source, **arguments)
        try:
            model_contract(source)
        except ValueError:
            checks.append({"rejected": arguments})
        else:
            raise AssertionError(f"Should reject {arguments}")

    # 已有部署 JSON 的字节必须保持不变，检查预览只能写 metadata/。
    make_model(source)
    live = folder / "sample.fp32.json"
    live.write_text('"existing deployed manifest"', encoding="utf-8")
    before = live.read_bytes()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/prepare_models.py"),
            str(source),
            "--metadata-only",
            "--output",
            str(folder),
        ],
        check=True,
    )
    assert live.read_bytes() == before
    preview = json.loads((folder / "metadata/sample.fp32.json").read_text(encoding="utf-8"))
    assert "engineSha256" not in preview
    checks.append({"metadataPreviewDoesNotOverwriteDeployment": True})

# 指定输出目录可复用同一回归，避免新结果覆盖历史验收证据。
output = (
    Path(os.environ.get("VISION_TEST_OUTPUT", ROOT / "artifacts/onboarding-20261013"))
    / "export-contract-checks.json"
)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(
    json.dumps({"passed": True, "count": len(checks), "checks": checks}, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"Export contract checks passed: {len(checks)}")
