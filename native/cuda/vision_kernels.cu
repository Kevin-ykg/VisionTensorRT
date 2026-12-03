// 参数约定：s/d 前缀分别表示源图/目标图；w/h 为宽高，stride 为源图行字节数。
// resizedWidth/Height 是取整后的缩放尺寸；left/top 与 cropX/Y 都是像素，不能代替连续坐标比例。
// 每次 launch 的指针已指向 batch 中的一张图，kernel 内不再添加 sample 偏移。
// count/area/n 等边界与 C++ Launch 的工作项数量必须配套。
// 每个线程处理一个像素或候选。HWC 输入是 BGR，NCHW 输出按 R/G/B 三平面排列。
// 分类：可分离抗锯齿三角滤波；22 位定点权重和 uint8 中间舍入匹配 PIL。
extern "C" __global__ void classify_horizontal(const unsigned char *src, unsigned char *dst, const int *coeff,
                                               int step, int sh, int stride, int dw)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dw * sh)
        return;
    int x = i % dw, y = i / dw;
    const int *k = coeff + x * step;
    // 系数表每行含源起点、有效权重数和定点权重；采样范围已在 CPU 端裁剪。
    int start = k[0], count = k[1];
    for (int c = 0; c < 3; c++)
    {
        int value = 1 << 21;
        for (int j = 0; j < count; j++)
            value += src[y * stride + (start + j) * 3 + c] * k[j + 2];
        dst[i * 3 + c] = (unsigned char)min(255, max(0, value >> 22));
    }
}

// 纵向滤波同时完成 BGR→RGB 和 /255；输出连续三个平面，没有图像行 padding。
extern "C" __global__ void classify_vertical(const unsigned char *src, float *dst, const int *coeff, int step,
                                             int dw, int dh)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dw * dh)
        return;
    int x = i % dw, y = i / dw;
    const int *k = coeff + y * step;
    int start = k[0], count = k[1];
    for (int c = 0; c < 3; c++)
    {
        int value = 1 << 21;
        for (int j = 0; j < count; j++)
            value += src[((start + j) * dw + x) * 3 + c] * k[j + 2];
        dst[(2 - c) * dw * dh + i] = min(255, max(0, value >> 22)) / 255.f;
    }
}

// 检测类任务：单次 kernel 融合 Letterbox、BGR→RGB、归一化及 HWC→NCHW。
// 半像素采样坐标 (x+0.5)*scale-0.5；padding 区保持 114。
extern "C" __global__ void preprocess(const unsigned char *src, int sw, int sh, int stride, float *dst,
                                      int dw, int dh, int resizedWidth, int resizedHeight, int left, int top,
                                      int cropX, int cropY)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dw * dh)
        return;
    int x = i % dw, y = i / dw, xx = x - left + cropX, yy = y - top + cropY;
    float v[3] = {114, 114, 114};
    if (xx >= 0 && yy >= 0 && xx < resizedWidth && yy < resizedHeight)
    {
        float sx = fmaxf(0.f, (xx + .5f) * sw / resizedWidth - .5f),
              sy = fmaxf(0.f, (yy + .5f) * sh / resizedHeight - .5f);
        int x0 = min((int)sx, sw - 1), y0 = min((int)sy, sh - 1), x1 = min(x0 + 1, sw - 1),
            y1 = min(y0 + 1, sh - 1);
        float ax = sx - x0, ay = sy - y0;
        for (int c = 0; c < 3; c++)
        {
            float a = src[y0 * stride + x0 * 3 + c] * (1 - ax) + src[y0 * stride + x1 * 3 + c] * ax;
            float b = src[y1 * stride + x0 * 3 + c] * (1 - ax) + src[y1 * stride + x1 * 3 + c] * ax;
            v[c] = floorf(a * (1 - ay) + b * ay + .5f);
        }
    }
    dst[i] = v[2] / 255.f;
    dst[dw * dh + i] = v[1] / 255.f;
    dst[2 * dw * dh + i] = v[0] / 255.f;
}

// 解码：BCN 读取 pred[c*n+i]，BNC 读取 pred[i*features+c]。
// 固定稀疏行保留 anchor 顺序，避免 atomic 压缩导致同分候选顺序不确定。
extern "C" __global__ void decode(const float *pred, float *rows, int n, int features, int nc, int layout,
                                  float threshold)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    // 当前契约没有独立 objectness：直接取各类别概率最大值，不能额外相乘。
    float score = -1;
    int cls = -1;
    for (int c = 0; c < nc; c++)
    {
        float s = pred[layout ? i * features + 4 + c : (4 + c) * n + i];
        if (s > score)
        {
            score = s;
            cls = c;
        }
    }
    int extra = features - 4 - nc, step = 7 + extra;
    float *row = rows + i * step;
    // 无效行仅写 score=-1，CPU 必须先检查此字段，不能读取该行未更新的几何数据。
    row[4] = (isfinite(score) && score >= threshold) ? score : -1;
    if (row[4] < 0)
        return;
    for (int c = 0; c < 4; c++)
        row[c] = pred[layout ? i * features + c : c * n + i];
    row[5] = cls;
    row[6] = i;
    for (int c = 0; c < extra; c++)
        row[7 + c] = pred[layout ? i * features + 4 + nc + c : (4 + nc + c) * n + i];
}

// 分割：每个线程计算一个选中实例的一个 prototype 像素，沿 mask 通道做点积。
extern "C" __global__ void mask_logits(const float *pred, const float *proto, const int *anchors, float *dst,
                                       int count, int area, int mc, int n, int features, int nc, int layout)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * area)
        return;
    // NMS 返回的是保留候选的原 anchor，不是其在排序列表中的排名。
    int obj = i / area, p = i % area, anchor = anchors[obj];
    float v = 0;
    for (int c = 0; c < mc; c++)
        v += pred[layout ? anchor * features + 4 + nc + c : (4 + nc + c) * n + anchor] * proto[c * area + p];
    dst[i] = v;
}

// 原型空间去 padding、双线性放大到原图；仅返回框内 ROI，logit>0 输出 255，否则 0。
extern "C" __global__ void mask_roi(const float *logits, unsigned char *dst, int pw, int ph, int x, int y,
                                    int w, int h, int cropX, int cropY, int cropw, int croph, int sw, int sh)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h)
        return;
    float sx = fmaxf(0.f, (x + i % w + .5f) * cropw / sw - .5f),
          sy = fmaxf(0.f, (y + i / w + .5f) * croph / sh - .5f);
    int xx = min((int)sx, cropw - 1), yy = min((int)sy, croph - 1);
    int x0 = xx + cropX, y0 = yy + cropY, x1 = min(xx + 1, cropw - 1) + cropX,
        y1 = min(yy + 1, croph - 1) + cropY;
    float ax = sx - xx, ay = sy - yy;
    float v = (logits[y0 * pw + x0] * (1 - ax) + logits[y0 * pw + x1] * ax) * (1 - ay) +
              (logits[y1 * pw + x0] * (1 - ax) + logits[y1 * pw + x1] * ax) * ay;
    dst[i] = v > 0 ? 255 : 0;
}
