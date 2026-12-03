#pragma once
#include "TensorRtEngine.hpp"
#include "vision_api.h"

namespace vision
{
    // resizedWidth/resizedHeight 是整数缩放尺寸，scaleX/scaleY 是坐标还原比例；整数取整后不能互相替代。
    struct Geometry
    {
        int resizedWidth{}, resizedHeight{}; // 缩放后的整数宽高，用于插值采样。
        int left{}, top{};                   // Letterbox 左、上填充，单位为模型输入像素。
        int cropX{}, cropY{};                // 分类中心裁剪起点，单位为缩放图像素。
        float scaleX{}, scaleY{};            // 原图到模型的连续缩放比例；恢复时除以该值。
    };

    struct Candidate
    {
        std::array<float, 4> box{}; // 模型输入像素空间的 [cx,cy,w,h]，尚未去 padding。
        float score{}, angle{};
        int cls{}, anchor{};      // 零基类别，以及排序前的原始候选索引（分割系数查找依据）。
        std::vector<float> extra; // 分割系数 / 关键点 / OBB 角度；检测为空。
    };

    // 只借用调用方像素。stride 为正的行字节数，可以含 padding；不接管或释放内存。
    struct ImageView
    {
        const uint8_t *pixels;
        int width, height, stride;
    };

    /// 检查 BGR24 借用指针、像素尺寸和字节 stride；不尝试读取越界内存。
    void ValidateImage(ImageView image);

    /// 先验证图像数组和 profile，再逐图验证并限制整批原图暂存内存。
    void ValidateBatch(const ImageView *images, int count, const VtBatchInfo &info);

    /// 每次推理的概率/IoU 阈值须有限且在 [0,1]；最大结果数与模型类别数分开处理。
    void ValidateOptions(const VtOptions &options, const VtConfig &config);

    /// 输入 width/height 是原图像素；返回模型输入像素空间的缩放尺寸、填充及连续比例。
    Geometry LetterboxGeometry(int width, int height, const VtConfig &config);

    /// 复制类别与置信度，初始化空关键点计数和无掩膜哨兵；框坐标由具体后处理填充。
    VtObject Identity(const Candidate &candidate);

    /// 去 padding 后除连续比例，输出原图中心坐标和宽高；OBB 不裁剪以免改变旋转几何。
    VtObject RestoreRectangle(const Candidate &candidate, const Geometry &geometry, int width, int height,
                              bool clip = true);

    /// 两个模型坐标框的轴对齐 IoU；无需先还原到原图，分母加 epsilon 防止零面积除零。
    float BoxIoU(const Candidate &a, const Candidate &b);

    /// 按置信度稳定降序，平分时保留原 anchor 顺序，再限制候选上限控制 CPU NMS 成本。
    void SortCandidates(std::vector<Candidate> &candidates);

    /// 返回借用输入 vector 元素的指针；禁止在坐标还原/掩膜系数提取前改变 candidates。
    std::vector<const Candidate *> GreedyNms(const std::vector<Candidate> &candidates,
                                             const VtOptions &options);

    // 每实例独占的输入暂存区、输出容器；这里只存数据，不编排推理流程。
    struct FrameData
    {
        Buffer image;
        HostBuffer upload;
        Geometry geometry;
        std::vector<VtObject> objects;
        std::vector<VtKeypoint> points;
        std::vector<uint8_t> masks;
        bool hasFrame{};

        /// 清空本帧逻辑长度，保留已分配容量；必须在上一批异步访问结束后调用。
        void Reset()
        {
            hasFrame = false;
            objects.clear();
            points.clear();
            masks.clear();
        }

        /// 压紧原图行到 pinned 暂存区后异步 H2D；first 控制整批起始事件，只标记一次。
        void Upload(ImageView source, TensorRtEngine &engine, bool first = true);
    };

    // 每张图独立持有上传缓冲、几何和结果。避免下一张 H2D 时覆盖上一张尚在使用的 pinned 内存。
    // 这里只保存与汇总数据；五个任务分别编排 Preprocess → 一次 RunInference → Postprocess。
    struct BatchData
    {
        std::vector<std::unique_ptr<FrameData>> frames;
        std::vector<VtResult> results;
        bool hasFrame{};
        /// 按实际 B 准备逐图容器，保留闲置容量；只清理本批将使用的帧。
        void Reset(int count);
        /// 同步计时并组成借用视图；指针到下一次推理或实例销毁前有效，C# 会在锁内复制。
        VtBatchResult Result(TensorRtEngine &engine, Clock::time_point start);
    };

    // 原始 YOLO head 解码原语，兼容 [B,C,N] / [B,N,C]；按 sample 取片，不执行 NMS。
    struct RawHead
    {
        int index{};    // TensorRtEngine.tensors 中输出张量的索引。
        int anchors{};  // N：候选数量，不是类别数。
        int features{}; // C：4+类别数+任务额外特征。
        int rowStep{};  // 解码行 [cx,cy,w,h,score,class,anchor,extra...] 的 float 数量。
        Buffer rows;
        HostBuffer download;
        /// 按特征数验证输出布局，不能仅凭长/短轴猜类别或候选数量。
        void Initialize(TensorRtEngine &engine, const VtConfig &config, int featureCount);
        /// sample 为零基批内索引；GPU 解码后同步 D2H，返回 CPU 自有候选数组。
        std::vector<Candidate> Decode(TensorRtEngine &engine, VtConfig config, float threshold, int sample);
    };
} // namespace vision
