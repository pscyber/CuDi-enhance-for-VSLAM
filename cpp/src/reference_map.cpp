#include "reference_map.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace {
double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

namespace {

// 与 Python 版 blur_gauss(..., blur='multires') 一致:
//   k = sigma < 5 ? 1 : (sigma < 25 ? 2 : (sigma < 100 ? 4 : 16))
//   k == 1 : 全分辨率 GaussianBlur(BORDER_REPLICATE)
//   否则   : INTER_AREA 缩小 k 倍 -> GaussianBlur(sigma/k) -> INTER_LINEAR 插回原尺寸
// 高斯是低通的，缩小 k 倍后 sigma/k 的模糊再插回来，与原位模糊差 <0.2%（见 README）
cv::Mat blur_multires(const cv::Mat& src, double sigma) {
    const int k = sigma < 5.0 ? 1 : (sigma < 25.0 ? 2 : (sigma < 100.0 ? 4 : 16));
    if (k == 1) {
        cv::Mat out;
        cv::GaussianBlur(src, out, cv::Size(0, 0), sigma, sigma, cv::BORDER_REPLICATE);
        return out;
    }
    const int w = src.cols, h = src.rows;
    cv::Mat small;
    cv::resize(src, small, cv::Size(w / k, h / k), 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(small, small, cv::Size(0, 0), sigma / k, sigma / k, cv::BORDER_REPLICATE);
    cv::Mat out;
    cv::resize(small, out, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    return out;
}

// 三通道取最大，单趟遍历（原实现 cv::split 会拷贝 3 份整图再 cv::max 两次）
cv::Mat channel_max_parallel(const cv::Mat& rgb) {
    const int H = rgb.rows, W = rgb.cols;
    cv::Mat lum(H, W, CV_32FC1);
    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range& r) {
        for (int y = r.start; y < r.end; ++y) {
            const float* s = rgb.ptr<float>(y);
            float* d = lum.ptr<float>(y);
            for (int x = 0; x < W; ++x) {
                const float a = s[3 * x], b = s[3 * x + 1], c = s[3 * x + 2];
                d[x] = a > b ? (a > c ? a : c) : (b > c ? b : c);
            }
        }
    });
    return lum;
}

}  // namespace

cv::Mat calc_illumination(const cv::Mat& rgb_f32, const ReferenceParams& p, RefProfile* prof) {
    const int H = rgb_f32.rows, W = rgb_f32.cols;
    auto t0 = std::chrono::steady_clock::now();

    // 1) 亮度图 = 三通道取最大（融合单趟 + 并行）
    cv::Mat lum = channel_max_parallel(rgb_f32);
    if (prof) prof->split = ms_since(t0);

    // 2) 三个尺度的高斯
    const double base = std::min(H, W);
    t0 = std::chrono::steady_clock::now();
    cv::Mat b1 = blur_multires(lum, p.sig_ratio[0] * base);
    if (prof) prof->blur1 = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    cv::Mat b2 = blur_multires(lum, p.sig_ratio[1] * base);
    if (prof) prof->blur2 = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    cv::Mat b3 = blur_multires(lum, p.sig_ratio[2] * base);
    if (prof) prof->blur3 = ms_since(t0);

    // 3) L = cbrt(b1*b2*b3) == exp(mean(log(b_k)))  （等权多尺度 MSR）
    t0 = std::chrono::steady_clock::now();
    cv::Mat L(H, W, CV_32FC1);
    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range& r) {
        for (int y = r.start; y < r.end; ++y) {
            const float* p1 = b1.ptr<float>(y);
            const float* p2 = b2.ptr<float>(y);
            const float* p3 = b3.ptr<float>(y);
            float* po = L.ptr<float>(y);
            for (int x = 0; x < W; ++x) {
                const double v = static_cast<double>(p1[x]) * p2[x] * p3[x];
                po[x] = static_cast<float>(std::cbrt(v));
            }
        }
    });
    if (prof) prof->cbrt = ms_since(t0);
    return L;
}

cv::Mat pool_grid(const cv::Mat& lum, int grid) {
    const int H = lum.rows, W = lum.cols;
    const int G = grid;

    // 像素 -> 格子 的归属: cy = (y*G)/H, cx = (x*G)/W  （整数除法, 与 Python 的 // 一致）
    std::vector<int> cy(H), cx(W);
    for (int y = 0; y < H; ++y) cy[y] = static_cast<int>(static_cast<long long>(y) * G / H);
    for (int x = 0; x < W; ++x) cx[x] = static_cast<int>(static_cast<long long>(x) * G / W);

    std::vector<double> sum(static_cast<size_t>(G) * G, 0.0);
    std::vector<int> cnt(static_cast<size_t>(G) * G, 0);

    for (int y = 0; y < H; ++y) {
        const float* row = lum.ptr<float>(y);
        const int rowbase = cy[y] * G;
        for (int x = 0; x < W; ++x) {
            const int idx = rowbase + cx[x];
            sum[idx] += static_cast<double>(row[x]);
            cnt[idx] += 1;
        }
    }

    cv::Mat g(G, G, CV_32FC1);
    for (int i = 0; i < G; ++i) {
        float* row = g.ptr<float>(i);
        for (int j = 0; j < G; ++j) {
            const int idx = i * G + j;
            row[j] = cnt[idx] > 0 ? static_cast<float>(sum[idx] / cnt[idx]) : 0.0f;
        }
    }
    return g;
}

cv::Mat message_passing(const cv::Mat& grid, int iters) {
    const int G = grid.rows;
    std::vector<double> cur(static_cast<size_t>(G) * G), nxt(cur.size());
    for (int i = 0; i < G; ++i) {
        const float* row = grid.ptr<float>(i);
        for (int j = 0; j < G; ++j) cur[i * G + j] = static_cast<double>(row[j]);
    }

    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < G; ++i) {
            for (int j = 0; j < G; ++j) {
                double acc = cur[i * G + j];
                int n = 1;
                for (int di = -1; di <= 1; ++di) {
                    const int ii = i + di;
                    if (ii < 0 || ii >= G) continue;
                    for (int dj = -1; dj <= 1; ++dj) {
                        if (di == 0 && dj == 0) continue;
                        const int jj = j + dj;
                        if (jj < 0 || jj >= G) continue;
                        acc += cur[ii * G + jj];
                        ++n;
                    }
                }
                nxt[i * G + j] = acc / n;   // 只对网格内的邻居取平均（不零填充）
            }
        }
        cur.swap(nxt);
    }

    cv::Mat out(G, G, CV_32FC1);
    for (int i = 0; i < G; ++i) {
        float* row = out.ptr<float>(i);
        for (int j = 0; j < G; ++j) row[j] = static_cast<float>(cur[i * G + j]);
    }
    return out;
}

cv::Mat compute_reference_map(const cv::Mat& rgb_f32, const ReferenceParams& p, RefProfile* prof) {
    const int H = rgb_f32.rows, W = rgb_f32.cols;
    auto t0 = std::chrono::steady_clock::now();

    cv::Mat L = calc_illumination(rgb_f32, p, prof);     // (H,W) 光照分量
    t0 = std::chrono::steady_clock::now();
    cv::Mat grid = pool_grid(L, p.grid);                 // (G,G) 每格均值
    if (prof) prof->pool = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    cv::Mat mgrid = message_passing(grid, p.mp_iters);   // (G,G) 交互后
    if (prof) prof->mp = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    cv::Mat up;
    cv::resize(mgrid, up, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);   // 双线性上采样回原尺寸
    if (prof) prof->resize = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    cv::Mat E(H, W, CV_32FC1);
    for (int y = 0; y < H; ++y) {
        const float* s = up.ptr<float>(y);
        float* d = E.ptr<float>(y);
        for (int x = 0; x < W; ++x) {
            float v = 1.0f - s[x];                        // 反转: 越暗 -> E 越大
            if (v < p.e_low) v = p.e_low;
            if (v > p.e_high) v = p.e_high;
            d[x] = v;
        }
    }
    if (prof) prof->clamp = ms_since(t0);
    return E;
}
