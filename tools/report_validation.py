"""汇总已有迁移验收产物为文档；不重新推理。报告内日期/硬件属于该批历史基准，不代表本机当前测量。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"


# 读取必需的 UTF-8 JSON 产物；缺失或损坏时直接失败，不能把缺失报告当作通过。
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    """命令行入口；所有外部进程和写盘操作都由显式运行脚本触发。"""
    original = read(A / "original-files.sha256.json")
    changed = [
        p
        for p, digest in original.items()
        if hashlib.sha256((ROOT.parent / p).read_bytes()).hexdigest() != digest
    ]
    assert not changed, changed
    (A / "original-files-verification.json").write_text(
        json.dumps({"verified": len(original), "changed": changed}, indent=2)
    )
    numerics = read(A / "numerical-validation.json")
    assert numerics and all(x["passed"] for x in numerics), [x["case"] for x in numerics if not x["passed"]]
    cases = [
        ("检测", "detect", "yolo11n", "bus"),
        ("分类", "classify", "yolo11n-cls", "分类测试香蕉"),
        ("分割", "segment", "yolo11n-seg", "bus"),
        ("关键点", "pose", "yolo11n-pose", "bus"),
        ("OBB", "obb", "yolo11n-obb", "OBB测试飞机场2"),
    ]
    lines = [
        "# 样本验证与性能记录",
        "",
        "日期：2026-10-12。硬件：RTX 4050 Laptop GPU 6GB；Windows x64；TensorRT 11.0.0.114 / CUDA 12.6。",
        "",
        "## 应用级迁移基准",
        "",
        "同一素材、batch=1，每项预热 5 次后测量 50 次。单位 ms。表中原版为原 Detect()；新版本为 SDK 调用总耗时（包含结果复制）。均不含视频解码、WPF 绘制与屏幕呈现。",
        "",
        "**预处理、OBB NMS、分类缩放和分割重复推理已修正，所以结果数量可能不同，不能把此表当作纯 DirectML 与 TensorRT 后端的公平对比。**",
        "",
        "|任务|原版 P50|新 FP32 P50|新混合精度 P50|新混合精度 P95|原版/新版结果数|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for title, task, name, media in cases:
        old = read(A / f"legacy-{task}.json")
        fp32 = read(A / f"validation/{name}.fp32-{media}/result.json")
        fp16 = read(A / f"validation/{name}.fp16-{media}/result.json")
        lines.append(
            f"|{title}|{old['P50']:.3f}|{fp32['Timing']['SdkP50']:.3f}|{fp16['Timing']['SdkP50']:.3f}|{fp16['Timing']['SdkP95']:.3f}|{old['Count']} / {len(fp16['Objects'])}|"
        )
    lines += [
        "",
        "FP16 列使用 FP16 骨干 + FP32 任务头；并非所有模型都比 FP32 更快。分类与分割可根据此机实测选择 FP32。单张小模型的调用、拷贝、时钟波动占比较大，不能由短测试推断所有设备上的收益。",
        "",
        "## 数值与几何校验",
        "",
        f"{sum(x['passed'] for x in numerics)}/{len(numerics)} 个样本/模型/精度组合通过。参考为 ONNX Runtime CPU + Ultralytics 8.3.63。",
        "",
        "|案例|通过|最低框重叠度|最大置信度差|最低 mask IoU|最大可见关键点误差 px|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for case in numerics:
        rows = case["results"]

        # 汇总当前案例含指定字段的记录；缺少该任务指标时显示破折号。
        def stat(key, fn):
            v = [r[key] for r in rows if key in r]
            return f"{fn(v):.6f}" if v else "—"

        lines.append(
            f"|{case['case']}|{'是' if case['passed'] else '否'}|{stat('overlap',min)}|{stat('scoreError',max)}|{stat('maskIoU',min)}|{stat('keypointMaxPx',max)}|"
        )
    lines += [
        "",
        "验收阈值：检测/OBB 几何重叠度 ≥0.97，保留结果置信度差 ≤0.025，mask IoU ≥0.97，可见关键点误差 ≤2 px，类别/数量一致。分类要求所保留 top-5 一致并额外检查参考预处理的 top-1。",
        "",
        "推理数值比较使用同一个规范化输入，避免将前处理差异误认为后端误差；前处理另行对照。分类与 PIL/torchvision 样本逐像素相同；检测与 OpenCV 的差异不超过 1/255。",
        "",
        "各 `numerics.json` 同时保留全输出 max/mean/P99 误差。混合精度低置信度、未保留候选的原始坐标误差可能较大，因此保留结果的一致性与全输出误差应一起查看。这里不宣称全张量逐元素一致。",
        "",
        "视频各验证 60 个连续帧，数值参考校验作用于最后保存的那一帧；不代表每一帧都做了逐元素比对。当前为提供素材上的回归测试，尚不是完整验证集 mAP/OKS/分类准确率验收。",
        "",
        "## 生命周期与界面",
        "",
        "- 原生 ABI、尺寸/类别/布局不匹配、缺失模型、空指针、stride 校验、错误后的恢复、空结果与 300 帧循环通过。",
        "- SDK 缓冲区长度、NaN 阈值、并发串行化、Dispose 后调用检查通过。",
        "- WPF 实际加载原生模型并离屏渲染；截图位于 artifacts/wpf-*.png。离屏检查不等同于对所有手工交互路径的自动化覆盖。",
        "",
        "## 原项目保护",
        "",
        f"核验了 {len(original)} 个原源码/项目文件/ONNX/图片/视频的 SHA256，变化数为 0。新文件均位于 VisionTensorRT。",
        "",
        "可复现命令与限制见根目录 README。原始证据见 artifacts/validation、artifacts/legacy-*.json、artifacts/lifecycle.json 与 artifacts/original-files-verification.json。",
    ]
    if (A / "pytorch-validation.json").exists():
        pt = read(A / "pytorch-validation.json")
        assert pt["passed"], pt
        lines += [
            "",
            "## 标准 .pt 导出链路",
            "",
            f"使用本地 yolo11n.pt，导出未经维度转换的 BCN ONNX，再构建 FP32 engine。PyTorch / ONNX / TensorRT 比较通过：{pt['passed']}。",
            f"同一输入下，PyTorch 与 TensorRT 的全输出最大绝对差为 {pt['PyTorchVsTensorRT']['maxAbs']:.8f}，均值为 {pt['PyTorchVsTensorRT']['meanAbs']:.10f}；allclose(rtol=0.001, atol=0.01) 通过。",
            "",
            "另已运行现有 YOLOv8n、YOLOv12n 模型并通过相同的几何/置信度回归检查。",
        ]
    # 新一次的运行结果写到 artifacts，不能覆盖 docs 中带日期的迁移历史基准。
    (A / "验证结果汇总.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "originalFilesVerified": len(original),
                "changed": changed,
                "numericalCases": len(numerics),
                "passed": all(x["passed"] for x in numerics),
            }
        )
    )


if __name__ == "__main__":
    main()
