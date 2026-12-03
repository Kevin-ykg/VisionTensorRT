# 自定义 Batch：从模型导出到批量结果

现在五类任务都支持固定 batch 和动态 batch。旧模型默认仍为 1；**修改界面选项或 JSON 不能改变旧 engine 的能力，必须重新导出/构建**。本功能只改变第 0 维 B，模型输入 H/W 仍固定。检测、分类、分割、关键点和 OBB 各自拥有完整的批量流程。

## 1. Batch 能减少哪种耗时

一次调用输入 B 张图片，所有图片前处理后组成 `[B,3,H,W]`，TensorRT **只执行一次 enqueueV3**，再逐张后处理。它不是循环调用 B 次单图 Detect。

|指标|含义|增大 Batch 后|
|---|---|---|
|整批延迟|调用 DetectBatch 到整批结果返回的时间|通常增加|
|单张均摊耗时|整批 SDK 耗时 / 图片数|可能减少，须实测|
|吞吐量|单位时间完成的真实图片数|GPU 利用率不足时往往提高，也可能下降|
|视频首帧等待|凑批、解码、整批推理后才能取得首帧结果|通常增加|

显存足够只是条件之一；模型大小、输入分辨率、GPU、TensorRT tactic、CPU NMS、掩膜和绘图都会影响收益。NVIDIA 也说明部分 GPU 上较小 batch 的缓存利用可能更好，见 [TensorRT batching 性能说明](https://docs.nvidia.com/deeplearning/tensorrt/11.4.0/performance/optimization.html)。建议实际测量 1、2、4、8，按吞吐量和延迟要求选择，不默认越大越快。

## 2. 推荐：构建可在 1–8 之间选择的模型

在项目根目录运行，替换训练权重和 Python 路径：

```powershell
$python = 'E:\Software\Miniconda\envs\yolo\python.exe'
.\导出模型.ps1 -Model 'D:\Training\parts\weights\best.pt' -Python $python `
  -ImageSize 640 -Precision fp32 -DynamicBatch `
  -MinBatchSize 1 -BatchSize 4 -MaxBatchSize 8 `
  -OutputDirectory '.\models\parts_batch'
```

- `MinBatchSize`：可执行的最小 B，通常设 1，便于单图和视频尾批。
- `BatchSize`：动态模式的 **opt**，TensorRT 为该形状选择优化策略；不表示只允许这个值。
- `MaxBatchSize`：最大 B。运行时支持 min..max 内的整数，包括 3、5 等。
- 本实现范围上限 64，不保证任意模型和分辨率都能在本机显存中运行到 64。

运行文件为 `best.b1-4-8.fp32.engine` 和 `best.b1-4-8.fp32.json`。首次建议 FP32 验证，再按相同参数改 `-Precision fp16`；此处 FP16 仍指项目的混合精度策略，I/O 为 FP32。分类按训练约定使用 224 等尺寸，OBB 示例为 1024，不要统一套用 640。

TensorRT profile 的含义及形状设置见 [NVIDIA 动态形状文档](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html)。本实现一个 engine 使用一个 profile；不支持动态 H/W、多输入、多 profile 自动切换。

## 3. 固定 Batch 与分步构建

如果业务总是恰好四张一组，可以构建固定 4：

```powershell
.\导出模型.ps1 -Model 'D:\Training\parts\weights\best.pt' -Python $python `
  -ImageSize 640 -Precision fp32 -BatchSize 4 `
  -OutputDirectory '.\models\parts_fixed4'
```

得到 `best.b4.fp32.engine/json`，每次 SDK 必须传 4 张。不能传 1、2 或 8。固定模型可能有更好的 tactic，但收益仍需同环境实测。省略所有 batch 参数会继续生成原来的固定 1 模型和文件名。

分步查看导出过程：

```powershell
& $python tools/export_pt.py 'D:\Training\parts\weights\best.pt' `
  --imgsz 640 --batch 4 --dynamic-batch --output '.\models\parts_batch\exported'
& $python tools/prepare_models.py '.\models\parts_batch\exported\best.onnx' `
  --batch-min 1 --batch-opt 4 --batch-max 8 --precision fp32 `
  --output '.\models\parts_batch'
```

导出器真正生成动态 B 的算子图，并用 ONNX Runtime 在两个 batch 下执行验证；它不会仅把静态图的维度名称改掉。已有静态 ONNX 无法通过 builder 参数变成动态模型，需要从 `.pt` 重新导出。已有合规的动态 ONNX 可以直接进入第二步。

构建成功后，`tools/check_engine.py` 还会在 GPU 上用零输入执行范围内的**每一个整数 B**，并切回 min；只有通过才发布 engine/JSON，结果写入 `batchValidation`。本机 TensorRT 11.0 曾出现 BNC profile 2/4/4 的 B=3 tactic 执行失败，独立 Python runtime 也可复现；改为 2/3/4 后通过。此为实际观察，不代表所有环境都有同样问题。若自检失败，保留诊断日志，尝试 min=1、其他 opt 或固定 B，并重新验证；不要手改 JSON 绕过。已有文件仍可能是上次成功产物，应检查导出命令退出状态。

JSON 的 `schemaVersion=2` 和 `batch: { min, opt, max, dynamic }` 记录构建能力；动态输出 shape 的第 0 维为 0，表示符号维而非空批。加载时 C++ 从 engine 读取真实 profile，SDK 与 JSON 再次核对。不带 batch 字段的旧 schema=1 文件按固定 1 读取。

## 4. C# 调用和结果读取

五类 SDK 类都继承同一个公开批量接口。假定 `images` 是调用方解码好的 `IReadOnlyList<BgrImage>`，每项含 BGR24 像素、宽高和正 stride：

```csharp
using var detector = new Detector(manifest, runtime);
Console.WriteLine($"范围 {detector.Batch.Min}..{detector.Batch.Max}，优化值 {detector.Batch.Opt}");
BatchPrediction batch = detector.DetectBatch(images, new InferenceOptions(0.25f, 0.45f));
for (int i = 0; i < batch.Results.Count; ++i)
{
    Prediction result = batch.Results[i]; // 与 images[i] 严格对应
    foreach (var item in result.Objects)
        Console.WriteLine($"图 {i}：{item.Label} {item.Confidence:F3}");
    var input = images[i];
    BgrImage annotated = detector.GenerateImage(input.Pixels, input.Width, input.Height, input.Stride, result);
}
Console.WriteLine($"整批 {batch.Timing.SdkTotalMs:F2} ms，均摊 {batch.AmortizedMs:F2} ms/张");
```

`DetectBatch(IReadOnlyList<BgrImageView>)` 接受 `IntPtr` 和每张图的 width/height/stride，无需复制 OpenCV 图像到托管数组。调用期间必须保活全部输入并禁止修改；返回结果由 SDK 复制，可以在下一次推理后保留。每张原图可有不同分辨率和行间距，但都会转换到该模型固定 H/W。

`Results[i].Timing` 引用的是**同一整批计时**，不能把它们相加或当作每张图片独立延迟。SDK 不自动拆批、补图或调整超出范围的值；错误会明确抛出异常。固定 B>1 的模型调用原 `Detect` 会报错；支持 B=1 的模型继续兼容原单图接口。

完整可编译示例是 [samples/BatchDemo/Program.cs](../samples/BatchDemo/Program.cs)，已加入解决方案；设为启动项目并选择 `BatchDemo (C# + C++)` 即可混合调试。无参数 F5 默认使用已验证的动态检测模型与两张素材。自定义参数为 `BatchDemo <模型.json> <图1> <图2> ...`，图片数量就是本次 B；结果保存到 `artifacts/batch-demo/`。模型初始化放在业务循环外。

## 5. WPF 本地视频

启动时递归扫描 `models` 及子目录，动态模型优先显示，并标明“动态 Batch 1–8”等范围；默认选中 `yolo11n.b1-4-8.fp16`。点击“加载选中模型”后，左侧 **Batch** 列表提供 engine 实际支持的数量，默认选 opt。处理开始后冻结本次选择；停止后可重新选择。新导出模型可点击“刷新模型列表”，也可用“选择模型说明文件…”加载目录外的模型。旧 batch=1 模型仍只提供 1。

### 只有三张图时会怎样

动态 batch 是 **engine 接受可变数量的能力**；每次数量由应用/SDK 输入决定，模型不会自己扫描图库、决定凑批数量或寻找最优 batch。对于 min=1、opt=4、max=8 的模型，`DetectBatch(三张图)` 会设置 B=3，执行一次 TensorRT 并返回三项结果；无需补到 4 或 8。opt=4 是构建优化点，不是必须凑齐的数量。

图库调度器可以按 `min(本次设定上限, 剩余图片数)` 取图：上限 4、剩余 3 时一批处理三张；剩余 11 时依次处理 4+4+3。前提是每批落在模型 min..max 内，固定 batch=4 或动态 min=4 时不足四张要由应用补齐/等待或另选模型；SDK 直接传三张会明确报错。

**当前 WPF“打开图片”每次只选一张**，不自动遍历图库；上述多图方式可通过 SDK 或 BatchDemo 使用。现有视频循环已经有按剩余帧数收尾的逻辑。批量图库的文件选取、调度和结果浏览属于应用层能力，与 engine 的动态输入能力分开。

视频先读取一批帧，进行一次 DetectBatch，再按原顺序逐帧绘图和交付界面。动态 min=1 的尾批直接按真实数量推理；固定 B 或 min>1 时，应用重复末帧补到 min，仅显示/统计真实帧。单张图片预览也会在需要时补齐最小批量；不会为了动态模型的 opt 额外复制图片。补齐逻辑在 `MainViewModel.PredictImages`，算法 SDK 不隐藏这个行为。

界面显示整批前处理/TensorRT/后处理/SDK 耗时，并额外显示有效图片数和均摊耗时。FPS 统计当前保存模式下的**真实完成帧吞吐量**：仅预览包含解码、推理、绘图和 UI 交付；开启保存还要求后台编码/JSON 写入完成，最终平均值包含队列排空和收尾。补齐图片不计入 FPS 或保存帧数。它不是单独 GPU FPS，也不是显示器刷新率。取消不打断正在执行的 CUDA/TensorRT 调用，会在随后的检查点生效。提前开启“保留结果用于保存”后，结束或停止时可保存标注视频与逐帧结果，详见 [结果保存指南](11_图像查看与结果保存指南.md)。本次只实现本地视频。

## 6. C++ 源码与内存

```text
VisionModel.DetectBatch / VisionModel.Batch.cs
  → vt_infer_batch / vision.cpp
  → DetectionTask::DetectBatch（其他四任务各自有同样入口）
      → ValidateBatch + SetBatchSize
      → 每图 Preprocess，写入 input.Sample(i)
      → RunInference：整个 batch 一次 enqueueV3
      → 每图 Postprocess，读取 output.Sample(i)
      → BatchData::Result 汇总独立结果
  → SDK 锁内复制所有 Results
```

`TensorRtEngine::Initialize` 根据 max 分配 I/O 显存；`SetBatchSize` 只切换活动形状，不反复分配 I/O。每图 `FrameData` 保存独立上传区、几何、对象、关键点和掩膜，避免图片之间覆盖或错配。分割 head 与 prototype 使用相同 sample 偏移，分类不同尺寸的滤波系数更新前等待流完成。CPU NMS/绘图仍可能成为瓶颈。

max 越大，初始化时 I/O 和 TensorRT context 的内存需求越大；运行过大批后，每图缓存保留供复用。因此降低当前 B 不保证立即释放显存。要降低预留容量，应构建更小 max 的 engine 并释放旧实例。当前还有限制：每个 I/O 张量小于 512 MiB、单图紧凑像素不超过 256 MiB、整批源像素不超过 512 MiB。显存不足请减小 max、输入尺寸或模型规模。

原 C ABI 的单图结构保持不变；新增 `VtImage`、`VtBatchInfo`、`VtBatchResult`、`vt_get_batch_info` 和 `vt_infer_batch`。直接 C ABI 使用者读取返回指针后，应在下一次推理前复制所需内容。SDK 与 Native DLL 请成对更新。

## 7. 验证入口

2026-10-13 本机 RTX 4050 Laptop 6 GB、CUDA 12.6、TensorRT 11.0、Release x64，YOLO11n 检测 640×640、FP16 主干/FP32 头、动态 profile 1/4/8，bus.jpg 重复组成批：每个 B 预热 10 次，测 50 次，得到下列一次测量结果。SDK 计时包含输入处理、TensorRT、后处理和托管复制，不包含图片解码、绘图、UI 或凑批等待。

|B|整批 P50 ms|整批 P95 ms|均摊 P50 ms/张|按 P50 折算吞吐 张/秒|
|---:|---:|---:|---:|---:|
|1|3.59|4.84|3.59|278|
|2|4.44|5.53|2.22|451|
|4|7.62|8.34|1.90|525|
|8|17.62|19.42|2.20|454|

这组样例中 B=4 的均摊耗时约减少 47%，吞吐约提高 89%，但整批延迟增加；B=8 比 B=4 慢。该结果用于说明取舍，不承诺其他模型、素材或设备有相同收益。原始数据在 `artifacts/batch-20261013/detect_fp16/report.json`；FP32、固定 4 和实际视频另有记录。

`tests/BatchHarness` 验证五任务的跨批量切换、混合尺寸/stride、结果与单图对照、mask/关键点、并发串行化、旧结果重绘、无效参数恢复；`--benchmark` 预热 10 次再测 50 次，报告整批 P50/P95、均摊耗时与吞吐量。测试中的数值容差允许不同 batch tactic 的浮点差异，不要求批量和单图逐字节相同。

`tests/batch_checks.py` 汇总批量模型、ONNX Runtime 原始张量对照和 WPF 尾批检查。模型准备和实际结果位于 `artifacts/batch-20261013`。历史 batch=1 模型另用现有 `refactor_regression.py` 检查结果及 61 个张量/掩膜哈希，避免本次功能改变旧调用结果。自训练模型仍须用自己的验证集验收精度和吞吐量。

`tests/batch_export_checks.py` 检查导出 profile 边界；`tests/batch_native_checks.py` 绕过 SDK 检查 C ABI、300 次批量调用和跨线程释放。`models/batch/detect_bnc_valid` 是通过验证的 BNC 2/3/4 模型；失败的 2/4/4 复现材料单独保存在验收目录，不能用于业务部署。

本次五任务的动态 FP32 1/4/4 模型位于 `models/batch/detect|classify|segment|pose|obb/`；检测 FP16 1/4/8 在 `models/batch/detect_fp16/`；固定 4 在 `models/batch/detect_fixed/`。权重来源与 SHA256 记录在 `artifacts/batch-20261013/weights-source.json`，构建记录在同目录的各导出日志中。`models/batch/export_checked/` 是经过最终导出命令和发布前逐 B 自检的 1/2/3 演练模型。
