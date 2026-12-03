"""绕过 SDK 直接检查新增 C ABI、错误恢复、动态形状切换与跨线程销毁。"""

import ctypes as c
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
settings = json.loads((ROOT / "local.settings.json").read_text())
directories = [
    os.add_dll_directory(settings["CudaBin"]),
    os.add_dll_directory(str(Path(settings["TensorRtLibrary"]).parent)),
]
lib = c.CDLL(str(ROOT / "native/bin/x64/Release/VisionNative.dll"))


class Config(c.Structure):
    _fields_ = [
        (n, c.c_int32)
        for n in (
            "size",
            "abi",
            "task",
            "width",
            "height",
            "classes",
            "layout",
            "keypoints",
            "keypoint_dims",
            "mask_channels",
            "max_detections",
            "device",
        )
    ]


class Options(c.Structure):
    _fields_ = [("confidence", c.c_float), ("iou", c.c_float), ("agnostic", c.c_int), ("maximum", c.c_int)]


class Image(c.Structure):
    _fields_ = [("pixels", c.c_void_p)] + [(n, c.c_int32) for n in ("width", "height", "stride", "reserved")]


class Info(c.Structure):
    _fields_ = [(n, c.c_int32) for n in ("size", "version", "minimum", "optimum", "maximum", "dynamic")]


class Batch(c.Structure):
    _fields_ = [("items", c.c_void_p), ("count", c.c_int), ("enqueues", c.c_int)] + [
        (n, c.c_double) for n in ("pre", "inference", "post", "total")
    ]


assert (c.sizeof(Image), c.sizeof(Info), c.sizeof(Batch)) == (24, 24, 48)
lib.vt_create.argtypes = [c.c_wchar_p, c.c_wchar_p, c.POINTER(Config), c.POINTER(c.c_void_p)]
lib.vt_destroy.argtypes = [c.c_void_p]
lib.vt_destroy.restype = None
lib.vt_last_error.restype = c.c_char_p
lib.vt_get_batch_info.argtypes = [c.c_void_p, c.POINTER(Info)]
lib.vt_infer_batch.argtypes = [c.c_void_p, c.POINTER(Image), c.c_int, c.POINTER(Options), c.POINTER(Batch)]
config = Config(48, 1, 0, 640, 640, 80, 0, 0, 0, 0, 100, 0)
options = Options(0.25, 0.45, 0, 100)
pixels = (c.c_uint8 * (223 * (349 * 3 + 7)))()
images = (Image * 9)(*[Image(c.addressof(pixels), 349, 223, 349 * 3 + 7, 0) for _ in range(9)])
engine = ROOT / "models/batch/detect_fp16/yolo11n.b1-4-8.fp16.engine"
checks = 0
for cycle in range(3):
    handle = c.c_void_p()
    assert (
        lib.vt_create(str(engine), settings["TensorRtLibrary"], c.byref(config), c.byref(handle)) == 0
    ), lib.vt_last_error()
    try:
        info = Info(24, 1)
        assert lib.vt_get_batch_info(handle, c.byref(info)) == 0
        assert (info.minimum, info.optimum, info.maximum, info.dynamic) == (1, 4, 8, 1)
        for size, version in ((0, 1), (23, 1), (24, 2)):
            invalid = Info(size, version)
            assert lib.vt_get_batch_info(handle, c.byref(invalid)) != 0
            checks += 1
        result = Batch()
        for count in (-1, 0, 9, 65):
            assert lib.vt_infer_batch(handle, images, count, c.byref(options), c.byref(result)) != 0
            assert result.count == 0 and result.items is None
            checks += 1
        assert lib.vt_infer_batch(None, images, 1, c.byref(options), c.byref(result)) != 0
        assert lib.vt_infer_batch(handle, None, 1, c.byref(options), c.byref(result)) != 0
        assert lib.vt_infer_batch(handle, images, 1, None, c.byref(result)) != 0
        assert lib.vt_infer_batch(handle, images, 1, c.byref(options), None) != 0
        checks += 4
        for field, value in (("reserved", 1), ("pixels", None), ("stride", 2), ("width", 16385)):
            previous = getattr(images[0], field)
            setattr(images[0], field, value)
            assert lib.vt_infer_batch(handle, images, 1, c.byref(options), c.byref(result)) != 0
            setattr(images[0], field, previous)
            checks += 1
        # 所有整数 B 均覆盖，来回切换并在每次调用后确认空图结果有效。
        for step in range(100):
            count = step % 8 + 1
            assert (
                lib.vt_infer_batch(handle, images, count, c.byref(options), c.byref(result)) == 0
            ), lib.vt_last_error()
            assert result.count == count and result.enqueues == 1 and result.items
            checks += 1
    finally:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(lib.vt_destroy, handle).result()
output = ROOT / "artifacts/batch-20261013/native-checks.json"
output.write_text(
    json.dumps({"passed": True, "checks": checks, "calls": 300, "crossThreadDestroy": 3}, indent=2),
    encoding="utf-8",
)
print(f"Batch native checks passed: {checks}")
