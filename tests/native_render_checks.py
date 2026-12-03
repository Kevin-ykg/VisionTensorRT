"""C ABI rendering bounds plus repeated task creation/destruction on a worker thread."""

import ctypes as c
import concurrent.futures
import json
from pathlib import Path
import lifecycle as base  # Also executes the existing ABI / 300-frame recovery checks.


class RenderOptions(c.Structure):
    _fields_ = [
        ("size", c.c_int),
        ("version", c.c_int),
        ("line", c.c_float),
        ("font", c.c_float),
        ("opacity", c.c_float),
        ("threshold", c.c_float),
        ("labels", c.c_int),
        ("confidence", c.c_int),
    ]


class Object(c.Structure):
    _fields_ = [(n, c.c_float) for n in ["cx", "cy", "width", "height", "confidence", "angle"]] + [
        (n, c.c_int)
        for n in [
            "class_id",
            "point_offset",
            "point_count",
            "mask_offset",
            "mask_x",
            "mask_y",
            "mask_width",
            "mask_height",
        ]
    ]


lib = base.lib
lib.vt_generate_image.argtypes = [
    c.c_void_p,
    c.c_void_p,
    c.c_int,
    c.c_int,
    c.c_int,
    c.POINTER(base.Result),
    c.c_void_p,
    c.c_int,
    c.c_void_p,
    c.c_int,
    c.POINTER(RenderOptions),
    c.c_void_p,
    c.c_int,
]
lib.vt_generate_image.restype = c.c_int
assert c.sizeof(RenderOptions) == 32 and c.sizeof(Object) == 56
code, handle = base.create(base.cfg)
assert code == 0, lib.vt_last_error()
source = (c.c_uint8 * 234)(*[(i * 7) % 255 for i in range(234)])
target = (c.c_uint8 * (24 * 9 + 32))(*([0xCD] * (24 * 9 + 32)))
destination = c.byref(target, 16)
result = base.Result()
options = RenderOptions(c.sizeof(RenderOptions), 1, 2, 18, 0.35, 0.5, 1, 1)


# 直接调用 C 绘图边界，验证 SDK 之外的指针/大小参数检查。
def draw(stride=24, dst=destination):
    return lib.vt_generate_image(
        handle, source, 7, 9, 26, c.byref(result), None, 0, None, 0, c.byref(options), dst, stride
    )


try:
    assert draw() == 0, lib.vt_last_error()
    assert bytes(target[:16]) == bytes([0xCD] * 16) and bytes(target[-16:]) == bytes([0xCD] * 16)
    for y in range(9):
        assert bytes(target[16 + y * 24 : 16 + y * 24 + 21]) == bytes(source[y * 26 : y * 26 + 21])
    assert draw(21) != 0  # 4-byte output row alignment required by GDI+.
    assert draw(dst=source) != 0  # Prevent overwriting the input via aliasing.
    options.version = 2
    assert draw() != 0
    options.version = 1
    obj = Object(3, 3, 4, 4, 1, 0, 0, 0, 1, -1, 0, 0, 0, 0)
    result.objects = c.addressof(obj)
    result.count = 1
    assert draw() != 0  # Missing keypoint buffer/range.
    obj.point_count = 0
    obj.mask_offset = 0
    obj.mask_width = obj.mask_height = 2
    assert draw() != 0  # Missing mask buffer/range.
    obj.mask_offset = -1
    assert draw() == 0, lib.vt_last_error()  # Error recovery.
finally:
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lib.vt_destroy, handle).result()

# Retain a primary context for comparable CUDA memory snapshots across model lifetimes.
cuda = c.WinDLL("nvcuda.dll")
cuda.cuDevicePrimaryCtxRetain.argtypes = [c.POINTER(c.c_void_p), c.c_int]
cuda.cuCtxPushCurrent_v2.argtypes = [c.c_void_p]
cuda.cuCtxPopCurrent_v2.argtypes = [c.POINTER(c.c_void_p)]
cuda.cuMemGetInfo_v2.argtypes = [c.POINTER(c.c_size_t), c.POINTER(c.c_size_t)]
context = c.c_void_p()
assert cuda.cuDevicePrimaryCtxRetain(c.byref(context), 0) == 0
assert cuda.cuCtxPushCurrent_v2(context) == 0
kernel = c.WinDLL("kernel32.dll")
kernel.GetCurrentProcess.restype = c.c_void_p
kernel.GetProcessHandleCount.argtypes = [c.c_void_p, c.POINTER(c.c_uint32)]
user = c.WinDLL("user32.dll")
user.GetGuiResources.argtypes = [c.c_void_p, c.c_uint32]


# 读取进程资源使用量，观察重复绘图后的句柄/内存变化。
def resources():
    free, total = c.c_size_t(), c.c_size_t()
    assert cuda.cuMemGetInfo_v2(c.byref(free), c.byref(total)) == 0
    handles = c.c_uint32()
    assert kernel.GetProcessHandleCount(kernel.GetCurrentProcess(), c.byref(handles))
    return {
        "gpuFreeBytes": free.value,
        "handles": handles.value,
        "gdiObjects": user.GetGuiResources(kernel.GetCurrentProcess(), 0),
    }


snapshots = []
names = ["yolo11n", "yolo11n-cls", "yolo11n-seg", "yolo11n-pose", "yolo11n-obb"]
blank = (c.c_uint8 * (321 * 241 * 3))()
try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for cycle in range(3):
            for task, name in enumerate(names):
                contract = json.loads((base.ROOT / f"models/{name}.fp32.json").read_text(encoding="utf-8"))
                config = base.Config(
                    c.sizeof(base.Config),
                    1,
                    task,
                    contract["width"],
                    contract["height"],
                    len(contract["labels"]),
                    {"BCN": 0, "BNC": 1, "BC": 2}[contract["layout"]],
                    contract.get("keypointCount", 0),
                    contract.get("keypointDimensions", 0),
                    contract.get("maskChannels", 0),
                    100,
                    0,
                )
                code, task_handle = base.create(config, str(base.ROOT / "models" / contract["engine"]))
                assert code == 0, lib.vt_last_error()
                try:
                    output = base.Result()
                    opts = base.Options(0.25, 0.45, 0, 100)
                    assert (
                        lib.vt_infer(task_handle, blank, 321, 241, 963, c.byref(opts), c.byref(output)) == 0
                    ), lib.vt_last_error()
                finally:
                    pool.submit(lib.vt_destroy, task_handle).result()
            snapshots.append(resources())
            print(f"resource cycle {cycle + 1}: {snapshots[-1]}", flush=True)
    # A desktop GPU can vary with other apps; allow a bounded 64 MiB drift after warm-up.
    assert snapshots[-1]["gpuFreeBytes"] >= snapshots[0]["gpuFreeBytes"] - 64 * 1024 * 1024, snapshots
    assert snapshots[-1]["handles"] <= snapshots[0]["handles"] + 8, snapshots
    assert snapshots[-1]["gdiObjects"] <= snapshots[0]["gdiObjects"] + 2, snapshots
finally:
    popped = c.c_void_p()
    cuda.cuCtxPopCurrent_v2(c.byref(popped))
    cuda.cuDevicePrimaryCtxRelease(0)

report = {
    "passed": True,
    "checks": [
        "ABI-size",
        "destination-canary",
        "padded-stride",
        "input-alias",
        "render-version",
        "point-range",
        "mask-range",
        "recovery",
        "cross-thread-destroy",
        "15-model-lifetimes",
    ],
    "resourcesAfterEachFiveModels": snapshots,
}
(base.ROOT / "artifacts/native-render-checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("Native render and resource checks passed.")
