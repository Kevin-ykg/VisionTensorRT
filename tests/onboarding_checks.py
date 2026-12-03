"""中文文档链接、VS 项目可见性及实际本地视频 FPS 回归。GPU 检查串行执行。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# 指定输出目录可复用同一回归，避免新结果覆盖历史验收证据。
OUTPUT = Path(os.environ.get("VISION_TEST_OUTPUT", ROOT / "artifacts/onboarding-20261013"))
MEDIA = ROOT.parent / "UltralyticsYOLO11/bin/Debug/net8.0-windows/测试图片"
parser = argparse.ArgumentParser()
parser.add_argument("--docs-only", action="store_true")
args = parser.parse_args()
OUTPUT.mkdir(parents=True, exist_ok=True)
report = {"documents": [], "solutionPaths": 0, "videos": []}

for file in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
    if file.parent.name == "docs":
        assert re.search(r"[\u4e00-\u9fff]", file.name), file
    text = file.read_text(encoding="utf-8-sig")
    for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
        if link.startswith(("http:", "https:", "#")):
            continue
        target = link.split("#")[0]
        assert (file.parent / target).exists(), (file.name, link)
    report["documents"].append(file.name)

solution = (ROOT / "VisionTensorRT.sln").read_text(encoding="utf-8-sig")
item_sections = re.findall(r"ProjectSection\(SolutionItems\).*?\n(.*?)EndProjectSection", solution, re.DOTALL)
paths = [
    line.split(" = ")[0].strip()
    for section in item_sections
    for line in section.splitlines()
    if " = " in line
]
paths += re.findall(r'^Project\([^\r\n]+? = "[^"]+", "([^"]+\.(?:csproj|vcxproj))"', solution, re.MULTILINE)
for path in paths:
    assert (ROOT / path.strip()).is_file(), path
report["solutionPaths"] = len(paths)
for file in (ROOT / "docs").glob("*.md"):
    assert f"docs\\{file.name}" in solution, file

icon = (ROOT / "src/VisionWpf/Assets/YoloVision.ico").read_bytes()
reserved, image_type, count = struct.unpack_from("<HHH", icon)
assert reserved == 0 and image_type == 1 and count == 7
for index in range(count):
    _, _, _, _, planes, bits, length, offset = struct.unpack_from("<BBBBHHII", icon, 6 + index * 16)
    assert planes == 1 and bits == 32 and offset + length <= len(icon)
    assert icon[offset : offset + 8] == b"\x89PNG\r\n\x1a\n"
report["iconSizes"] = [16, 24, 32, 48, 64, 128, 256]

if not args.docs_only:
    for configuration in ("Debug", "Release"):
        app = ROOT / f"src/VisionWpf/bin/{configuration}/net8.0-windows/VisionStudio.exe"
        for video in ("测试.mp4", "对焦测试.mp4"):
            screenshot = OUTPUT / f"video-{configuration}-{Path(video).stem}.png"
            subprocess.run(
                [
                    str(app),
                    "--video-smoke",
                    str(ROOT / "models/yolo11n.fp16.json"),
                    str(MEDIA / video),
                    str(screenshot),
                ],
                check=True,
                timeout=120,
            )
            stats = json.loads(Path(str(screenshot) + ".fps.json").read_text(encoding="utf-8"))
            assert stats["VideoFrames"] == 60 and stats["VideoAverageFps"] > 0, stats
            assert "—" not in stats["VideoFpsText"] and "已结束" in stats["VideoProgressText"], stats
            native = Path(Path(str(screenshot) + ".native.txt").read_text(encoding="utf-8"))
            assert native.samefile(app.parent / "VisionNative.dll")
            report["videos"].append({"configuration": configuration, "video": video, **stats})
            print(
                f"{configuration} {video}: {stats['VideoFrames']} frames, {stats['VideoAverageFps']:.1f} FPS",
                flush=True,
            )

# 原项目和用户自己的 VS 调试设置保持原内容。
original = json.loads((ROOT / "artifacts/original-files.sha256.json").read_text(encoding="utf-8"))
for path, digest in original.items():
    assert hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest() == digest, path
snapshot = json.loads(
    (ROOT / "artifacts/refactor-baseline-20261013/snapshot.json").read_text(encoding="utf-8")
)
user_settings = "native\\VisionNative.vcxproj.user"
assert hashlib.sha256((ROOT / user_settings).read_bytes()).hexdigest() == snapshot[user_settings]
report["userDebugSettingsUnchanged"] = True
report["originalFilesUnchanged"] = len(original)
report["passed"] = True
name = "documentation-checks.json" if args.docs_only else "onboarding-checks.json"
(OUTPUT / name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(
    f"Checks passed: {len(report['documents'])} documents, {len(paths)} solution paths, {len(report['videos'])} videos"
)
