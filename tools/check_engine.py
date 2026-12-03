"""构建后、发布前的真实 GPU 执行检查；不依赖 PyTorch 或本项目 DLL。

TensorRT build 成功并不证明 profile 的每个 B 都能执行。Windows CUDA Driver
通过 ctypes 分配最大 I/O，并逐一执行合法 B；失败时不交付 engine/JSON。
这只检查执行能力，不代替真实验证集的数值/准确率验收。
"""

import ctypes as c


# 反序列化实际 plan，核验连续 FP32 I/O 与 batch 形状，再逐个 B 执行；失败即拒绝发布。
def verify_engine(plan, trt, logger, batch, input_name):
    driver = c.WinDLL("nvcuda.dll")
    signatures = {
        "cuInit": [c.c_uint],
        "cuDeviceGet": [c.POINTER(c.c_int), c.c_int],
        "cuDevicePrimaryCtxRetain": [c.POINTER(c.c_void_p), c.c_int],
        "cuDevicePrimaryCtxRelease_v2": [c.c_int],
        "cuCtxPushCurrent_v2": [c.c_void_p],
        "cuCtxPopCurrent_v2": [c.POINTER(c.c_void_p)],
        "cuStreamCreate": [c.POINTER(c.c_void_p), c.c_uint],
        "cuStreamDestroy_v2": [c.c_void_p],
        "cuStreamSynchronize": [c.c_void_p],
        "cuMemAlloc_v2": [c.POINTER(c.c_uint64), c.c_size_t],
        "cuMemFree_v2": [c.c_uint64],
        "cuMemsetD8Async": [c.c_uint64, c.c_ubyte, c.c_size_t, c.c_void_p],
    }
    for name, arguments in signatures.items():
        getattr(driver, name).argtypes = arguments
        getattr(driver, name).restype = c.c_int

    # 经 ctypes 调用 CUDA Driver API 并检查错误码；输出通过传入指针写回，失败立即抛出。
    def cuda(name, *arguments):
        code = getattr(driver, name)(*arguments)
        if code:
            raise RuntimeError(f"Engine self-check: {name} failed, CUDA code {code}")

    device, primary, stream = c.c_int(), c.c_void_p(), c.c_void_p()
    allocated, tested = [], []
    pushed = False
    runtime = engine = context = None
    try:
        cuda("cuInit", 0)
        cuda("cuDeviceGet", c.byref(device), 0)
        cuda("cuDevicePrimaryCtxRetain", c.byref(primary), device)
        cuda("cuCtxPushCurrent_v2", primary)
        pushed = True
        cuda("cuStreamCreate", c.byref(stream), 1)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(bytes(plan))
        if engine is None:
            raise RuntimeError("Engine self-check: deserialization failed")
        context = engine.create_execution_context()
        if context is None:
            raise RuntimeError("Engine self-check: cannot create execution context")
        shape = list(engine.get_tensor_shape(input_name))
        shape[0] = batch["max"]
        if batch["dynamic"]:
            if not context.set_input_shape(input_name, shape):
                raise RuntimeError("Engine self-check: maximum batch shape rejected")
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if (
                engine.get_tensor_dtype(name) != trt.float32
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
            ):
                raise ValueError("Engine requires contiguous FP32 I/O")
            dimensions = context.get_tensor_shape(name)
            elements = 1
            for dimension in dimensions:
                if dimension <= 0:
                    raise ValueError("Unresolved runtime output shape")
                elements *= dimension
            if elements >= 128 * 1024 * 1024:
                raise ValueError("Engine I/O tensor exceeds native 512 MiB limit; reduce maximum batch")
            pointer = c.c_uint64()
            cuda("cuMemAlloc_v2", c.byref(pointer), elements * 4)
            allocated.append(pointer)
            cuda("cuMemsetD8Async", pointer, 0, elements * 4, stream)
            if not context.set_tensor_address(name, pointer.value):
                raise RuntimeError("Engine self-check: tensor address rejected")
        # max 分配、min 首次执行，再逐个 B 切换；最后回到 min，模拟应用的真实用法。
        sizes = list(range(batch["min"], batch["max"] + 1))
        for count in sizes + [batch["min"]]:
            shape[0] = count
            if batch["dynamic"] and not context.set_input_shape(input_name, shape):
                raise RuntimeError(f"Engine self-check: batch={count} shape rejected")
            if not context.execute_async_v3(stream.value):
                raise RuntimeError(
                    f"Engine self-check failed at batch={count}, profile={batch}. Engine/JSON were not published. "
                    "Try another opt/profile (usually min=1), or a fixed batch; inspect TensorRT diagnostics."
                )
            cuda("cuStreamSynchronize", stream)
            tested.append(count)
        return {"passed": True, "testedBatchSizes": tested, "input": "zeros", "device": 0}
    finally:
        # 即使 enqueue 报错，也先等在途操作，再逆序释放；不能留下下一次构建的脏 context。
        if stream.value:
            driver.cuStreamSynchronize(stream)
        context = engine = runtime = None
        for pointer in allocated:
            driver.cuMemFree_v2(pointer)
        if stream.value:
            driver.cuStreamDestroy_v2(stream)
        if pushed:
            popped = c.c_void_p()
            driver.cuCtxPopCurrent_v2(c.byref(popped))
        if primary.value:
            driver.cuDevicePrimaryCtxRelease_v2(device)
