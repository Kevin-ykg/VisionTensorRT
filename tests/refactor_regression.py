"""Compare current validation outputs against the immutable pre-refactor snapshot."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "artifacts/refactor-baseline-20261013"
# 指定输出目录可复用同一回归，避免新结果覆盖历史验收证据。
CURRENT = Path(os.environ.get("VISION_VALIDATION_OUTPUT", ROOT / "artifacts/validation"))
OUTPUT = Path(os.environ.get("VISION_TEST_OUTPUT", ROOT / "artifacts"))
OUTPUT.mkdir(parents=True, exist_ok=True)
report = {"cases": [], "files": [], "originalFiles": {}}

for old_path in sorted((BASELINE / "results").glob("*/result.json")):
    case = old_path.parent.name
    before = json.loads(old_path.read_text(encoding="utf-8"))
    after = json.loads((CURRENT / case / "result.json").read_text(encoding="utf-8"))
    render = json.loads((CURRENT / case / "render-checks.json").read_text(encoding="utf-8"))
    # Timing is intentionally excluded. Objects include keypoints, mask ROI/area and class order.
    # 数值比较不拿本次输出作新基线；浮点计时受时钟/负载影响，所以只排除 Timing。
    same = before["Objects"] == after["Objects"]
    report["cases"].append({"case": case, "objectsExactlyEqual": same, "renderPassed": render["passed"]})

for relative, digest in json.loads(
    (BASELINE / "numeric-files.sha256.json").read_text(encoding="utf-8")
).items():
    same = hashlib.sha256((CURRENT / relative).read_bytes()).hexdigest() == digest
    report["files"].append({"path": relative, "sha256Equal": same})

original = json.loads((ROOT / "artifacts/original-files.sha256.json").read_text(encoding="utf-8"))
changed = [
    path
    for path, digest in original.items()
    if hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest() != digest
]
report["originalFiles"] = {"count": len(original), "changed": changed}
report["passed"] = (
    len(report["cases"]) == 19
    and len(report["files"]) > 0
    and not changed
    and all(item["objectsExactlyEqual"] and item["renderPassed"] for item in report["cases"])
    and all(item["sha256Equal"] for item in report["files"])
)
(OUTPUT / "refactor-regression.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(
    json.dumps(
        {
            "passed": report["passed"],
            "cases": len(report["cases"]),
            "tensorAndMaskFiles": len(report["files"]),
            "originalFiles": report["originalFiles"],
        }
    )
)
assert report["passed"], "See artifacts/refactor-regression.json"
