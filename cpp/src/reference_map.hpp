// 参考图（曝光条件图 E）的计算 —— Python 版 retinex_illum.py / illum_grid.py /
// grid_interact.py / make_exposure.py 四个脚本的 C++ 合并实现。
//
// 流程（与 Python 版逐步骤等价，只有 blur 用 multires 那一档）:
//   1. lum  = max(R,G,B)                                  三通道取最大
//   2. 三次高斯: σ = {0.02, 0.08, 0.25} × min(H,W)
//        σ < 20  → 全分辨率 GaussianBlur
//        σ < 100 → 1/4 分辨率模糊再插回
//        否则    → 1/16 分辨率模糊再插回        (multires 近似, 与原版差 ~3e-4)
//   3. L    = cbrt(b1 * b2 * b3)                          等权多尺度 MSR 的几何平均
//   4. 网格 50×50: 像素 (y,x) 归属 (y*50/H, x*50/W) 的格子, 每格取均值
//   5. 交互 7 次: 每格 ← {自身 + 网格内 8 邻域} 的均值     (FieldScale 式 MP 的对称版)
//   6. 双线性上采样回原尺寸, E = clamp(1 - L_up, 0.2, 0.8)
//
// 全程没有归一化 / gamma / 拉伸 / 量化, 数值与原 Python 链路一致。
#pragma once

#include <opencv2/core.hpp>

struct ReferenceParams {
    int grid = 50;                      // 网格边长
    int mp_iters = 7;                   // Message Passing 迭代次数
    float e_low = 0.2f;                 // 曝光下限（论文经验值）
    float e_high = 0.8f;                // 曝光上限
    float sig_ratio[3] = {0.02f, 0.08f, 0.25f};   // 三个高斯尺度（相对短边）
};

// 可选的子阶段计时（ms），传给 compute_reference_map 才会填
struct RefProfile {
    double split = 0, blur1 = 0, blur2 = 0, blur3 = 0, cbrt = 0;
    double pool = 0, mp = 0, resize = 0, clamp = 0;
};

// 参考图 E: 输入 RGB float32 (CV_32FC3, 值域 [0,1])，输出单通道 float32 (H×W, [e_low, e_high])
cv::Mat compute_reference_map(const cv::Mat& rgb_f32, const ReferenceParams& p = ReferenceParams(),
                              RefProfile* prof = nullptr);

// 分开暴露，便于单独对比/调试
cv::Mat calc_illumination(const cv::Mat& rgb_f32, const ReferenceParams& p);   // 光照分量 L (H×W)
cv::Mat pool_grid(const cv::Mat& lum, int grid);                              // (H×W) -> (grid×grid)
cv::Mat message_passing(const cv::Mat& grid, int iters);                      // 对称 MP
