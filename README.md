# VisionTensorRT / Vision Studio

独立的 Windows x64 视觉推理项目：WPF 界面、C# SDK、C++ 原生任务实现、CUDA 前处理和解码、TensorRT 推理。

原 `UltralyticsYOLO11` 项目不变。旧源码只在 `tests/LegacyBaseline` 中以链接方式编译，用于测量迁移前的行为。原模型和测试素材只读使用。

首次接手先读 **[项目接手与阅读指南](docs/00_项目接手与阅读指南.md)**。部署新权重按 **[训练模型导出与部署实战](docs/05_训练模型导出与部署实战.md)**；是否支持某个 YOLO 版本请看 **[兼容性矩阵](docs/06_模型兼容性与扩展指南.md)**。中文文档已全部加入解决方案的 **文档** 节点；按文件职责定位和设置断点请看 **[开发导航与模块职责](docs/13_开发导航与模块职责.md)**。

注释约定、格式化工具和最近的源码整理验证见 [代码注释与格式维护规范](docs/12_代码注释与格式维护规范.md)。

## 在 Visual Studio 中开发与调试

打开 **VisionTensorRT.sln**，选择 **Debug / x64**，以 **VisionWpf** 为启动项目，按 F5。解决方案已包含可直接构建的 **VisionNative.vcxproj**，WPF 构建时会自动构建原生 DLL 并复制同配置的 DLL/PDB。

- 界面设计：`VisionWpf → MainWindow.xaml`，打开“设计”或“拆分”视图。已配置设计时示例数据，不需要加载模型或初始化 CUDA。
- C++ / TensorRT：`VisionDetection / VisionClassification / VisionSegmentation / VisionPose / VisionObb → Source Files`；底层执行在 `VisionCore`。
- CUDA：`VisionNative → Resources → vision_kernels.cu`，修改后重新生成即可；源码作为 DLL 资源嵌入，再由 NVRTC 在加载模型时编译。
- C# / C++ 混合调试：启动配置 `Vision Studio (C# + C++)` 已启用 `nativeDebugging`，可在 `vt_create`、`vt_infer` 和 SDK 中设置断点。

详细操作、源码调用链、CUDA 设备调试边界及常见问题见 **[Visual Studio 开发说明](docs/02_开发环境与调试指南.md)**。

## 在当前电脑运行

双击根目录的 **启动界面.cmd**。

1. 选择模型，点击“加载选中模型”。初次加载包括 engine 反序列化、显存分配、CUDA kernel 编译和预热。
2. 打开图片或视频。模型中的任务信息决定检测框、分类、掩膜、关键点或旋转框的显示方式。
3. 视频在后台逐帧处理，“停止处理”在当前帧完成后生效。等待 UI 接收当前帧后再处理下一帧，不积压无界队列。
4. 停止处理后可切换模型。置信度和 IoU 参数在下一次处理时生效。
5. 右侧画面支持滚轮缩放、左键按住拖动；“适应窗口”恢复完整显示。
6. 处理结束后，点击结果区域右上角“保存结果…”，选择位置导出原尺寸标注 PNG 或 MP4，并同时生成 `.png.json` / `.mp4.json`。JSON 使用缩进/换行和可读中文，省略分割掩膜；标注媒体保留分割效果。视频不含音轨；停止后可保存已处理片段。换输入/模型或退出前请先保存。

主界面、窗口和 EXE 使用同源的 YOLO 风格原创图标；视频图像右上角显示处理 FPS、累计帧数及平均 FPS。输入区可切换“保留结果用于保存”：关闭后跳过图片/视频编码和 JSON；开启时视频通过有界队列并行编码。FPS 包括当前模式下的解码、推理、绘图与 UI 交付，开启保存还计入缓存及最终收尾，不是 `1000 / TensorRT 推理毫秒`。本次仅支持本地文件。查看交互、保存格式、结果 JSON 及源码入口见 **[图像查看与结果保存指南](docs/11_图像查看与结果保存指南.md)**。

本机运行库路径保存在 `local.settings.json`，仅供本机使用。部署到其他机器应重新配置并构建对应 GPU 的 engine。

输入区的 **单图低延迟（增加待机功耗）** 默认开启：加载时先准备单图 batch，等待选图时后台持续预热；真实图片/视频处理时暂停。关闭可减少空闲 GPU 占用，也方便在算法中设置断点。图片右上角显示 **单图响应**，包含预热退出等待、解码、推理、绘图、启用时的缓存及 UI 交付；下方 SDK 卡片只计算法调用。细节及复现入口见 [单图响应与预热](docs/11_图像查看与结果保存指南.md#7-单图响应与空闲预热2026-10-14)。

## 工程结构

```text
VisionTensorRT.sln
src/VisionWpf/         WPF / MVVM，图片视频输入、生成图显示和交互
src/VisionSdk/         Detector / Classifier / Segmenter / PoseEstimator / ObbDetector
src/VisionSdk/Tasks/   每个任务独立文件、构造函数和 Detect 方法
native/               VisionNative.vcxproj：统一 C ABI 动态库
native/projects/      五任务静态库 + VisionCore 工程
native/src/tasks/     各任务完整 Initialize / Preprocess / RunInference / Postprocess / GenerateImage
native/src/core/      TensorRT、CUDA、内存与共有数学原语
native/src/rendering/ C++ 绘图原语
native/cuda/          可直接编辑的 vision_kernels.cu
build/                同配置原生 DLL/PDB 的项目依赖与复制规则
models/               engine + JSON 契约，离线构建用 ONNX
tools/                构建、.pt 导出、engine 构建、独立数值校验
tests/VisionHarness/  SDK 集成、计时、图片视频验证、张量和结果导出
tests/LegacyBaseline/ 原 C# + DirectML 基准（未改动算法）
tests/lifecycle.py    ABI、错误恢复、stride、空结果、连续推理回归
samples/TaskDemo/     直接 new 任务 → Detect → 读取结果的独立调试示例
artifacts/            日志、验证结果、可视化和基准报告
docs/                 架构、性能与验证说明
```

WPF、SDK 和原生算法库相互隔离。C# SDK 不引用 WinForms、WPF、OpenCV 或 Python；图像接口只要求 BGR24 缓冲区。视频解码由 WPF 输入适配层使用 OpenCvSharp 完成。

## 构建

当前验证组合：Windows 11 x64、.NET 8、Visual Studio 2026 / MSBuild / MSVC、CUDA Toolkit 12.6、TensorRT **11.0.0.114**、RTX 4050 Laptop 6GB。Visual Studio 需要“.NET 桌面开发”和“使用 C++ 的桌面开发”工作负载。

```powershell
python tools/build.py
python tools/build.py --configuration Debug
```

`build.py` 使用 vswhere 找到 Visual Studio 的完整 MSBuild，构建与 IDE 相同的 C++ / C# 解决方案。也可直接使用 IDE 的“生成解决方案”。混合解决方案需要 Visual Studio MSBuild，不能用只带 .NET SDK 的 `dotnet build` 代替。构建 WPF 和 C++ 本身不需要 Python；Python 只是命令行便利入口及离线导出工具。

CUDA kernels 用 NVRTC 在初始化时编译，避免旧 CUDA 的 nvcc 对新版 MSVC 的限制；每帧不会重新编译。`native/CMakeLists.txt` 保留为独立原生库的可选构建入口。

原生输出为 `native/bin/x64/Debug` 或 `Release`，WPF/测试程序目录得到同配置的 DLL/PDB。SDK 优先加载应用目录中的 DLL，`local.settings.json` 的 NativeLibrary 作为无本地 DLL 时的后备路径。测性能使用 Release。

原生头文件由 `tools/bootstrap_headers.py` 从 NVIDIA 官方 TensorRT `v11.0` 固定提交获取。`deps/tensorrt/source.json` 记录提交与哈希。头文件必须与运行库版本匹配。

配置新的本机路径：

```powershell
python tools/configure_local.py --tensorrt "X:\TensorRT\lib\nvinfer_11.dll" --cuda "X:\CUDA\bin"
```

不要把多个不匹配版本的 TensorRT DLL 放在同一运行目录。项目通过绝对路径及进程级 DLL 搜索目录加载依赖，不修改系统 PATH。

## 从训练模型生成 engine

当前机器的离线导出 Python 为 `E:\Software\Miniconda\envs\yolo\python.exe`。工具优先读取本项目 `deps/python` 中固定版本的辅助包，不修改已有 Python 环境。

```powershell
.\导出模型.ps1 -Model "X:\training\best.pt" `
  -Python "E:\Software\Miniconda\envs\yolo\python.exe" -ImageSize 640 -Precision fp16
```

也可把 `-Model` 指向标准 ONNX，跳过 PyTorch 导出。分类模型应指定其训练/导出所用尺寸，如 224；OBB 示例为 1024。

`.pt` 先复制到新项目的 `models/exported` 再导出，避免 Ultralytics 在原训练目录旁写文件。流程为 `.pt → 标准 ONNX → TensorRT engine + JSON`。运行 WPF/SDK 无需 Python。

TensorRT 11 使用强类型网络。本项目的 `fp16` 表示**骨干网络 FP16、任务输出头 FP32 的混合精度**，不是所有层强制 FP16。转换策略和 engine SHA256 记录在 JSON；CPU ONNX 参考验证精度。不要仅根据后缀判断精度。

`prepare_models.py` 生成纯 TensorRT plan；不直接接受带 Ultralytics 元数据前缀的 engine 文件。模型说明文件须与 engine 同目录，加载时校验哈希、输入尺寸、类别数及输出布局。

## SDK 用法

```csharp
var runtime = RuntimeSettings.Load("local.settings.json");
using var detector = new Detector("models/yolo11n.fp16.json", runtime);
Prediction result = detector.Detect(bgrBytes, width, height, stride,
    new InferenceOptions(Confidence: 0.25f, IoU: 0.45f));
foreach (var box in result.Objects)
    Console.WriteLine($"{box.Label}: {box.Confidence:F3}");
BgrImage annotated = detector.GenerateImage(bgrBytes, width, height, stride, result);
```

其他任务替换为 `Classifier`、`Segmenter`、`PoseEstimator`、`ObbDetector`，或用 `VisionModel.Open` 按契约选择。结果坐标均为原图像素，角度为弧度；掩膜为原图边界框 ROI 内的 0/255 单通道数据。SDK 在返回前复制原生结果，后续推理不会覆写已返回的结果。

五个任务是独立类，位于同一个 SDK 类库中，五个 C++ 静态库各自拥有完整任务流程和执行引擎实例，最后链接成统一 VisionNative.dll。`Predict()` 保留兼容。将 `TaskDemo` 设为启动项目可以直接调试构造、Detect 和结果读取；`.pt` 加载位置、WPF 创建任务的位置与完整调用链见 **[任务 API 与模型流程](docs/03_任务接口与调用流程.md)**。

关键点连线由 JSON 中的 `skeleton` 定义（从 0 开始的索引对）。已知 COCO Pose 示例会生成对应连线；自定义关键点模型没有连线定义时只画点，避免仅凭点数套用错误的人体骨架。

一个实例串行执行并同步 Dispose；多个实例各自管理 TensorRT context 和 CUDA stream。调用指针接口时，调用者必须保证图像内存在返回前有效且不被修改。C++ 异常转换为错误码和线程局部错误信息，C# 使用 SafeHandle 管理生命周期。

## 验证与计时

```powershell
& "E:\Software\Miniconda\envs\yolo\python.exe" tools/run_validation.py --iterations 50 --legacy --numerics
& "E:\Software\Miniconda\envs\yolo\python.exe" tests/lifecycle.py
```

不要在构建 engine 或有其他 GPU 重负载时测量。每个模型预热后记录 P50/P95，测试程序输出原图、标注图、掩膜、规范化输入和原始输出张量。

- CUDA events：H2D + GPU 前处理、TensorRT 推理。
- 后处理/调度：原生总耗时扣除上面两项，包含 CPU NMS、GPU 掩膜、同步与主机调度。
- SDK 总耗时：含 P/Invoke 和托管结果复制；**不含图片/视频解码、GenerateImage 原生绘图或屏幕呈现**。
- 原 DirectML 基准：原 `Detect()` 耗时；因原前处理及部分算法不同，属于应用级迁移对比，不是单独的推理后端对比。

独立数值验证使用 ONNX Runtime CPU 和 Ultralytics 8.3.63 的 NMS、坐标恢复、掩膜处理。分类前处理另外对照 PIL/torchvision；检测前处理对照 Ultralytics/OpenCV。

验证素材为用户提供的少量图片和视频，结果不等同于完整数据集 mAP、分类准确率、OKS 或工业场景验收。更换模型或精度策略应重新验证。

## 当前输入边界

- Windows x64 + NVIDIA GPU；支持固定或动态 batch（范围 1–64，以 engine profile 为准），固定 H/W、NCHW RGB 输入，I/O FP32，内部可混合精度。导出、SDK DetectBatch 和 WPF 选择方式见 [批量推理指南](docs/10_批量推理与Batch配置指南.md)。
- 已验证 YOLO11n 五任务，以及提供的 YOLOv8n / YOLOv12n 检测 ONNX；按无 objectness raw head 契约核验 BCN / BNC。其他尺寸/任务/新版本的证据边界见兼容性矩阵，固定 8.3.63 导出器不保证能加载任意新版 .pt。
- 任务：检测、分类、实例分割、关键点、OBB。分类目前使用默认 RGB /255、方形中心裁剪的 Ultralytics 契约；自定义均值方差或多标签分类需额外适配。
- 不支持经典 YOLOv5 objectness、内置 NMS、end-to-end 或动态 H/W；拒绝已知不兼容格式。形状检查无法证明任意自定义网络的语义，接入前须对照 raw 输出与参考结果。
- NMS 在 C++ CPU 上执行，候选解码与掩膜在 GPU；不宣称整个后处理都在 GPU。
- 分类抗锯齿系数按输入尺寸缓存；检测是双线性 letterbox、补值 114。检测缩放与 OpenCV 可有不超过 1 灰度级的舍入差异。

更详细的设计与实测结果见 `docs/01_架构与数据契约.md` 和 `docs/07_迁移基准与历史验证.md`。

## 2026-10-13 完整任务重构

源码导航见 [任务实现指南](docs/04_五类任务源码导航.md)，架构与所有权见 [01_架构与数据契约.md](docs/01_架构与数据契约.md)，本次验证记录见 [08_任务重构验收记录.md](docs/08_任务重构验收记录.md)。旧 Detect/Predict 和 C ABI 1 保持兼容；新增 GenerateImage 在 C++ 完成五类任务绘图，WPF 只显示返回图像。
