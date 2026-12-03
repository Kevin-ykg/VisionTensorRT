"""Native ABI regression checks independent of the managed SDK."""

import ctypes as c
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
settings = json.loads((ROOT / "local.settings.json").read_text())
dirs = [
    os.add_dll_directory(settings["CudaBin"]),
    os.add_dll_directory(str(Path(settings["TensorRtLibrary"]).parent)),
]
lib = c.CDLL(settings["NativeLibrary"])


class Config(c.Structure):
    _fields_ = [
        (n, c.c_int32)
        for n in [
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
        ]
    ]


class Options(c.Structure):
    _fields_ = [("confidence", c.c_float), ("iou", c.c_float), ("agnostic", c.c_int), ("max", c.c_int)]


class Result(c.Structure):
    _fields_ = [
        ("objects", c.c_void_p),
        ("points", c.c_void_p),
        ("masks", c.c_void_p),
        ("count", c.c_int),
        ("point_count", c.c_int),
        ("mask_bytes", c.c_int),
        ("reserved", c.c_int),
        ("pre", c.c_double),
        ("infer", c.c_double),
        ("post", c.c_double),
        ("total", c.c_double),
    ]


lib.vt_create.argtypes = [c.c_wchar_p, c.c_wchar_p, c.POINTER(Config), c.POINTER(c.c_void_p)]
lib.vt_create.restype = c.c_int
lib.vt_destroy.argtypes = [c.c_void_p]
lib.vt_destroy.restype = None
lib.vt_last_error.restype = c.c_char_p
lib.vt_infer.argtypes = [
    c.c_void_p,
    c.c_void_p,
    c.c_int,
    c.c_int,
    c.c_int,
    c.POINTER(Options),
    c.POINTER(Result),
]
lib.vt_infer.restype = c.c_int
engine = str(ROOT / "models/yolo11n.fp32.engine")
cfg = Config(c.sizeof(Config), 1, 0, 640, 640, 80, 1, 0, 0, 0, 100, 0)


# 把给定配置传入 vt_create，返回状态和 handle；用例自行检查结果并配对销毁。
def create(config, path=engine):
    h = c.c_void_p()
    code = lib.vt_create(path, settings["TensorRtLibrary"], c.byref(config), c.byref(h))
    return code, h


checks = []
for field, value in [("abi", 2), ("width", 320), ("classes", 81), ("layout", 0)]:
    bad = Config.from_buffer_copy(cfg)
    setattr(bad, field, value)
    for _ in range(3):
        code, h = create(bad)
        assert code != 0 and h.value is None, field
    checks.append("reject-" + field)
code, h = create(cfg, str(ROOT / "models/does-not-exist.engine"))
assert code != 0 and h.value is None
lib.vt_destroy(None)
code, h = create(cfg)
assert code == 0, lib.vt_last_error()
try:
    opt = Options(0.25, 0.45, 0, 100)
    result = Result()
    image = (c.c_uint8 * (321 * 241 * 3 + 241 * 7))()  # exercise positive non-contiguous stride
    stride = 321 * 3 + 7
    code = lib.vt_infer(h, image, 321, 241, stride, c.byref(opt), c.byref(result))
    assert code == 0, lib.vt_last_error()
    assert result.count == 0
    for bad_stride in [0, -1, 321 * 3 - 1]:
        assert lib.vt_infer(h, image, 321, 241, bad_stride, c.byref(opt), c.byref(result)) != 0
    assert lib.vt_infer(h, None, 321, 241, stride, c.byref(opt), c.byref(result)) != 0
    for _ in range(300):
        assert (
            lib.vt_infer(h, image, 321, 241, stride, c.byref(opt), c.byref(result)) == 0
        ), lib.vt_last_error()
    checks += [
        "missing-engine",
        "null-destroy",
        "padded-stride",
        "invalid-stride",
        "null-image",
        "empty-result",
        "300-frame-recovery",
    ]
finally:
    lib.vt_destroy(h)
(ROOT / "artifacts/lifecycle.json").write_text(json.dumps({"passed": True, "checks": checks}, indent=2))
print(json.dumps({"passed": True, "checks": checks}))
