"""混合精度图转换：保留 FP32 I/O 与任务头，主干转换为 FP16。

这里修改的是离线 ONNX 图，不是推理时的 tensor 类型猜测。
转换结果会保存并通过独立数值参考验证；不要仅以 engine 能构建判断精度正确。
"""

import onnx
from onnx import TensorProto, helper
from onnxruntime.transformers.float16 import convert_float_to_float16


# 将主干转为 FP16，同时保护指定任务头与 FP32 I/O；清理冗余 Cast 后重新校验拓扑。
def mixed_precision(model, protected):
    model = convert_float_to_float16(model, keep_io_types=True, node_block_list=protected)
    # 转换器可能在相邻受保护节点之间插入 FP32→FP16→FP32。
    # 此往返会损失精度，需消除它，才能真正保留任务头的中间值。
    values = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    types = {value.name: value.type.tensor_type.elem_type for value in values}
    types.update({value.name: value.data_type for value in model.graph.initializer})

    # 读取 Cast 的目标 ONNX 元素类型；缺失属性返回 0，避免误判为可消除的转换。
    def cast_target(node):
        return next((attribute.i for attribute in node.attribute if attribute.name == "to"), 0)

    while True:
        producers = {output: node for node in model.graph.node for output in node.output}
        consumers = {}
        for node in model.graph.node:
            for value in node.input:
                consumers.setdefault(value, []).append(node)
        removed = False
        for second in list(model.graph.node):
            if second.op_type != "Cast" or cast_target(second) != TensorProto.FLOAT:
                continue
            first = producers.get(second.input[0])
            if first is None or first.op_type != "Cast" or cast_target(first) != TensorProto.FLOAT16:
                continue
            if types.get(first.input[0]) != TensorProto.FLOAT or len(consumers.get(first.output[0], [])) != 1:
                continue
            # 保留第二节点输出名称，避免破坏图输出和后续节点引用。
            second.CopyFrom(
                helper.make_node(
                    "Identity", [first.input[0]], list(second.output), name=second.name + "_preserve_fp32"
                )
            )
            model.graph.node.remove(first)
            removed = True
            break  # 图发生变化，重新生成生产者/消费者索引。
        if not removed:
            break

    # ORT 会把新增 Cast 附加在末尾；按依赖恢复拓扑顺序后才能交给 checker/parser。
    known = (
        {value.name for value in model.graph.input} | {value.name for value in model.graph.initializer} | {""}
    )
    pending = list(model.graph.node)
    ordered = []
    while pending:
        ready = [node for node in pending if all(value in known for value in node.input)]
        if not ready:
            raise ValueError("Conversion produced an unresolved or cyclic ONNX graph")
        for node in ready:
            ordered.append(node)
            known.update(node.output)
            pending.remove(node)
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    referenced = {value for node in model.graph.node for value in list(node.input) + list(node.output)}
    info = [value for value in model.graph.value_info if value.name in referenced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(info)
    onnx.checker.check_model(model)
    return model
