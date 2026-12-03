"""Fetch the C++ headers matching the locally installed TensorRT, without changing it."""

import hashlib
import json
from pathlib import Path
import urllib.request
import time


# 读取公开 URL 的原始字节，最多重试四次；写文件由下方下载流程负责。
def fetch(url):
    for attempt in range(4):
        try:
            return urllib.request.urlopen(url, timeout=20).read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1)


ROOT = Path(__file__).resolve().parents[1]
TAG = "v11.0"
api = f"https://api.github.com/repos/NVIDIA/TensorRT/git/ref/tags/{TAG}"
ref = json.loads(fetch(api))
sha = ref["object"]["sha"]
if ref["object"]["type"] == "tag":
    sha = json.loads(fetch(ref["object"]["url"]))["object"]["sha"]
dest = ROOT / "deps/tensorrt/include"
dest.mkdir(parents=True, exist_ok=True)
files = json.loads(fetch(f"https://api.github.com/repos/NVIDIA/TensorRT/contents/include?ref={sha}"))
manifest = {"tag": TAG, "commit": sha, "files": {}}
for item in files:
    if item["type"] == "file" and item["name"].endswith(".h"):
        data = fetch(item["download_url"])
        (dest / item["name"]).write_bytes(data)
        manifest["files"][item["name"]] = hashlib.sha256(data).hexdigest()
license_data = fetch(f"https://raw.githubusercontent.com/NVIDIA/TensorRT/{sha}/LICENSE")
(dest.parent / "LICENSE").write_bytes(license_data)
(dest.parent / "source.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Fetched {len(manifest['files'])} headers at {sha}")
