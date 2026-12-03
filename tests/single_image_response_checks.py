"""串行验证相同实例的间隔单图响应、结果一致性和空闲预热开关；不以连续视频代替单图基准。"""

import hashlib
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/single-image-response-20261014/wpf"
MEDIA = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
APP = ROOT / "src/VisionWpf/bin/Release/net8.0-windows/VisionStudio.exe"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "artifacts/result-cache"
    before = set(cache.iterdir()) if cache.exists() else set()
    rows = []
    for name, manifest in (
        ("fp16-fixed", "models/yolo11n-seg.fp16.json"),
        ("fp32-dynamic", "models/batch/segment/yolo11n-seg.b1-4-4.fp32.json"),
    ):
        result_hash = None
        for mode in ("off", "on"):
            shot = OUT / f"{name}-{mode}.png"
            with Path(str(shot) + ".log").open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    [
                        str(APP),
                        "--image-latency-smoke",
                        str(ROOT / manifest),
                        str(MEDIA / "bus.jpg"),
                        str(shot),
                        mode,
                    ],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=120,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            if result.returncode:
                error = Path(str(shot) + ".error.txt")
                raise AssertionError(
                    error.read_text(encoding="utf-8") if error.exists() else result.returncode
                )
            data = json.loads(Path(str(shot) + ".json").read_text(encoding="utf-8"))
            measured = [r for r in data["rows"] if r["phase"].startswith("idle10s")]
            assert len(measured) == 3 and data["passed"]
            for row in measured:
                assert row["ImageResponseMs"] >= row["timing"]["SdkTotalMs"]
                assert row["WarmupWaitMs"] <= row["ImageResponseMs"]
                assert (row["WarmupPulses"] > 0) == (mode == "on")
                result_hash = result_hash or row["resultHash"]
                assert result_hash == row["resultHash"], "空闲预热开关改变了检测/分割结果"
            summary = {
                "model": name,
                "mode": mode,
                "responseMedianMs": statistics.median(r["ImageResponseMs"] for r in measured),
                "sdkMedianMs": statistics.median(r["timing"]["SdkTotalMs"] for r in measured),
                "trtMedianMs": statistics.median(r["timing"]["InferenceMs"] for r in measured),
                "waitMedianMs": statistics.median(r["WarmupWaitMs"] for r in measured),
            }
            rows.append(summary)
            print(json.dumps(summary), flush=True)
    assert not (set(cache.iterdir()) - before), "仅预览测试遗留了缓存"
    report = {
        "passed": True,
        "samplesPerMode": 3,
        "idleSeconds": 10,
        "rows": rows,
        "nativeSha256": hashlib.sha256((APP.parent / "VisionNative.dll").read_bytes()).hexdigest(),
        "sdkSha256": hashlib.sha256((APP.parent / "VisionSdk.dll").read_bytes()).hexdigest(),
        "measurement": "Same instance, bus.jpg, batch=1, Release offscreen real WPF; save off; model load/file dialog excluded, warmup join/decode/draw/UI handoff included. No display refresh measurement.",
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
