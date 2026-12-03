"""TensorRT 构建资源边界；返回 plan 的独立 bytes 后释放 builder/profile，再由调用方验证和发布。"""


def build_plan(model, contract, workspace_mib, trt, logger, source_path):
    """workspace_mib 单位 MiB，仅限制构建工作区；profile 的 min/opt/max 不改变固定 H/W。"""
    # min/max 决定合法范围，opt 影响 tactic 搜索；更大显存不意味着运行时可越过 max。
    batch = contract["batch"]
    with (
        trt.Builder(logger) as builder,
        builder.create_network(0) as network,
        trt.OnnxParser(network, logger) as parser,
    ):
        if not parser.parse(model.SerializeToString()):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config = builder.create_builder_config()
        if batch["dynamic"]:
            profile = builder.create_optimization_profile()
            fixed = (3, contract["height"], contract["width"])
            profile.set_shape(
                contract["inputName"],
                (batch["min"], *fixed),
                (batch["opt"], *fixed),
                (batch["max"], *fixed),
            )
            config.add_optimization_profile(profile)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024**2)
        if hasattr(trt.BuilderFlag, "TF32"):
            config.clear_flag(trt.BuilderFlag.TF32)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT build failed: {source_path}")
        plan_bytes = bytes(plan)
    # TensorRT Python 的 context manager 不保证释放；显式移除引用后再创建验证 runtime。
    del plan, parser, network, config, builder
    if batch["dynamic"]:
        del profile
    return plan_bytes
