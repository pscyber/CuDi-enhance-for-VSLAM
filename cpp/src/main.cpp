// CuDi C++ 推理程序
//   输入一张（或一个目录的）原图 -> 快速算出参考图 E -> 原图 + E 通过学生网络(ONNX) -> 增强图
//
// 用法:
//   cudi_enhance <输入图|输入目录> <输出图|输出目录> [选项]
//     --model <path>   学生网络 onnx（默认自动查找，见 find_model()）
//     --e-out <path>   额外把参考图 E 存成 8bit png（round(E*255)，无任何拉伸）；
//                      批量模式下按目录处理
//     --const <v>      不使用自适应参考图，改用常数曝光图 E = v（如 --const 0.65）
//     --bench <N>      单张图的基准测试：重复 N 次，打印冷启动与稳态耗时
//     --quiet          批量模式下不逐张打印
//     --help           显示用法
//
// 与 Python 链路一致的处理：
//   - 读图转 RGB、float32、除以 255
//   - 参考图 E 在**原尺寸**上算，然后与图像一起从左上角裁到 16 的倍数
//   - 输出尺寸 = 裁剪后的尺寸（如 1072x720），存 PNG 时 clamp[0,1] 后 *255 取整

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "onnx_runner.hpp"
#include "reference_map.hpp"

namespace fs = std::filesystem;

namespace {

struct Timing {
    double map = 0, prep = 0, infer = 0, post = 0;
};

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool is_image(const fs::path& p) {
    std::string e = p.extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return std::tolower(c); });
    return e == ".png" || e == ".jpg" || e == ".jpeg" || e == ".bmp" || e == ".tif" || e == ".tiff";
}

// 找 student.onnx，不依赖当前工作目录。顺序：
//   1) 环境变量 CUDI_MODEL
//   2) 可执行文件同目录（cmake install 之后可放在一起）
//   3) <exe>/../share/cudi_enhance/student.onnx（cmake install 的默认布局）
//   4) 当前目录的 student.onnx / cpp/student.onnx（在仓库里直接跑 build 目录的二进制）
std::string find_model() {
    if (const char* env = std::getenv("CUDI_MODEL"); env && *env && fs::exists(env)) return env;

    fs::path exe_dir;
    try {
        exe_dir = fs::read_symlink("/proc/self/exe").parent_path();
    } catch (...) {
        exe_dir = fs::current_path();
    }
    const std::vector<fs::path> cands = {
        exe_dir / "student.onnx",                                    // 与二进制放一起
        exe_dir / ".." / "student.onnx",                             // build/ 的上一级（仓库里的 cpp/）
        exe_dir / ".." / "share" / "cudi_enhance" / "student.onnx",  // cmake install 布局
        fs::current_path() / "student.onnx",
        fs::current_path() / "cpp" / "student.onnx",
    };
    for (const auto& c : cands) {
        std::error_code ec;
        if (fs::is_regular_file(c, ec)) return c.lexically_normal().string();
    }
    return {};
}

// 处理一张图；返回 false 表示失败
bool process_one(const std::string& in_path, const std::string& out_path, const std::string& e_path,
                 OnnxRunner& runner, Timing& tm, RefProfile* profile = nullptr, double const_e = -1.0) {
    RefProfile prof;
    cv::Mat bgr = cv::imread(in_path, cv::IMREAD_COLOR);
    if (bgr.empty()) { std::fprintf(stderr, "读图失败: %s\n", in_path.c_str()); return false; }
    const int H = bgr.rows, W = bgr.cols;

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);          // [0,1] float32 RGB

    // ---------------- 参考图 E（全分辨率）----------------
    auto t0 = std::chrono::steady_clock::now();
    cv::Mat E;
    if (const_e >= 0.0)
        E = cv::Mat(H, W, CV_32FC1, cv::Scalar(static_cast<float>(const_e)));   // 常数曝光图
    else
        E = compute_reference_map(rgb, ReferenceParams(), profile ? &prof : nullptr);
    tm.map = ms_since(t0);

    // ---------------- 裁剪到 16 的倍数 + 转 CHW ----------------
    t0 = std::chrono::steady_clock::now();
    const int h = H - H % 16, w = W - W % 16;
    const size_t plane = static_cast<size_t>(h) * w;
    std::vector<float> xbuf(static_cast<size_t>(3) * h * w), ebuf(plane), obuf(static_cast<size_t>(3) * h * w);
    for (int y = 0; y < h; ++y) {
        const cv::Vec3f* srp = rgb.ptr<cv::Vec3f>(y);
        const float* erp = E.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            xbuf[idx] = srp[x][0];
            xbuf[plane + idx] = srp[x][1];
            xbuf[2 * plane + idx] = srp[x][2];
            ebuf[idx] = erp[x];
        }
    }
    tm.prep = ms_since(t0);

    // ---------------- 学生网络推理 ----------------
    t0 = std::chrono::steady_clock::now();
    runner.run(xbuf.data(), ebuf.data(), obuf.data(), h, w);
    tm.infer = ms_since(t0);

    // ---------------- 转回图像并保存 ----------------
    t0 = std::chrono::steady_clock::now();
    cv::Mat out_rgb(h, w, CV_8UC3);
    for (int y = 0; y < h; ++y) {
        cv::Vec3b* drp = out_rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            const float v[3] = {obuf[idx], obuf[plane + idx], obuf[2 * plane + idx]};
            for (int c = 0; c < 3; ++c) {
                const float t = v[c] < 0.f ? 0.f : (v[c] > 1.f ? 1.f : v[c]);
                drp[x][c] = static_cast<unsigned char>(t * 255.0f + 0.5f);
            }
        }
    }
    cv::Mat out_bgr;
    cv::cvtColor(out_rgb, out_bgr, cv::COLOR_RGB2BGR);
    if (!cv::imwrite(out_path, out_bgr)) {
        std::fprintf(stderr, "写图失败: %s\n", out_path.c_str());
        return false;
    }
    if (!e_path.empty()) {
        cv::Mat e8(H, W, CV_8UC1);
        for (int y = 0; y < H; ++y) {
            const float* s = E.ptr<float>(y);
            unsigned char* d = e8.ptr<unsigned char>(y);
            for (int x = 0; x < W; ++x) {
                const float t = s[x] < 0.f ? 0.f : (s[x] > 1.f ? 1.f : s[x]);
                d[x] = static_cast<unsigned char>(t * 255.0f + 0.5f);   // 忠实编码, 不拉伸
            }
        }
        cv::imwrite(e_path, e8);
    }
    tm.post = ms_since(t0);
    if (profile) *profile = prof;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const char* usage =
        "用法: %s <输入图|输入目录> <输出图|输出目录> [选项]\n"
        "  --model <path>   学生网络 onnx（默认自动查找 student.onnx，也可用环境变量 CUDI_MODEL）\n"
        "  --e-out <path>   同时输出参考图 E（8bit png, round(E*255)），批量模式按目录\n"
        "  --cpu            强制 CPU 推理（默认优先 CUDA）\n"
        "  --const <v>      不用自适应参考图，改用常数曝光图 E = v（如 --const 0.65）\n"
        "  --bench <N>      单张图基准测试：重复 N 次，打印冷启动与稳态耗时\n"
        "  --quiet          批量模式下不打印进度\n"
        "  --help           显示本帮助\n";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") { std::printf(usage, argv[0]); return 0; }
    if (argc < 3) { std::fprintf(stderr, usage, argv[0]); return 1; }

    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    std::string model_path;
    std::string e_out;
    bool use_gpu = true, quiet = false, profile = false;
    int bench = 1;
    double const_e = -1.0;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--e-out" && i + 1 < argc) e_out = argv[++i];
        else if (a == "--cpu") use_gpu = false;
        else if (a == "--quiet") quiet = true;
        else if (a == "--profile") profile = true;
        else if (a == "--const" && i + 1 < argc) const_e = std::atof(argv[++i]);
        else if (a == "--bench" && i + 1 < argc) bench = std::max(1, std::atoi(argv[++i]));
        else { std::fprintf(stderr, "未知参数: %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty()) model_path = find_model();
    if (model_path.empty()) {
        std::fprintf(stderr,
                     "找不到 student.onnx。请用 --model 指定，或放到可执行文件同目录，"
                     "或设置环境变量 CUDI_MODEL。\n");
        return 1;
    }

    OnnxRunner runner(model_path, use_gpu, 0);

    // ---------------- 批量模式：输入是目录 ----------------
    if (fs::is_directory(in_path)) {
        std::vector<fs::path> files;
        for (const auto& ent : fs::directory_iterator(in_path))
            if (ent.is_regular_file() && is_image(ent.path())) files.push_back(ent.path());
        std::sort(files.begin(), files.end());
        if (files.empty()) { std::fprintf(stderr, "目录里没有图片: %s\n", in_path.c_str()); return 1; }

        fs::create_directories(out_path);
        if (!e_out.empty()) fs::create_directories(e_out);
        std::printf("输入 %s  共 %zu 张  ->  %s   (推理: %s, 曝光: %s)\n",
                    in_path.c_str(), files.size(), out_path.c_str(), runner.provider().c_str(),
                    const_e >= 0.0 ? (std::string("常数 ") + std::to_string(const_e)).c_str() : "自适应 E");

        double s_map = 0, s_prep = 0, s_infer = 0, s_post = 0;
        int done = 0, fail = 0;
        const auto t_all = std::chrono::steady_clock::now();
        for (size_t i = 0; i < files.size(); ++i) {
            const std::string stem = files[i].stem().string();
            const std::string op = (fs::path(out_path) / (stem + ".png")).string();
            const std::string ep = e_out.empty() ? "" : (fs::path(e_out) / (stem + "_E.png")).string();
            Timing tm;
            if (!process_one(files[i].string(), op, ep, runner, tm, nullptr, const_e)) { ++fail; continue; }
            ++done;
            if (i > 0) { s_map += tm.map; s_prep += tm.prep; s_infer += tm.infer; s_post += tm.post; }
            if (!quiet && ((i + 1) % 20 == 0 || i + 1 == files.size()))
                std::printf("  %zu/%zu ...\n", i + 1, files.size()), std::fflush(stdout);
        }
        const double total = ms_since(t_all);
        const int n = std::max(1, done - 1);
        std::printf("完成 %d 张 (失败 %d)\n", done, fail);
        if (done > 1)
            std::printf("稳态平均: 参考图 %.2f ms | 预处理 %.2f ms | 推理 %.2f ms | 后处理+存盘 %.2f ms | 纯计算 %.2f ms\n",
                        s_map / n, s_prep / n, s_infer / n, s_post / n, (s_map + s_prep + s_infer) / n);
        std::printf("墙钟总耗时 %.2f s (平均 %.1f ms/张, 含读图/存盘/CUDA 冷启动)\n",
                    total / 1000.0, total / std::max(1, done));
        return fail ? 2 : 0;
    }

    // ---------------- 单张模式 ----------------
    if (bench > 1) {
        double first_map = 0, first_infer = 0, s_map = 0, s_prep = 0, s_infer = 0, s_post = 0;
        Timing tm;
        for (int it = 0; it < bench; ++it) {
            if (!process_one(in_path, out_path, e_out, runner, tm, nullptr, const_e)) return 1;
            if (it == 0) { first_map = tm.map; first_infer = tm.infer; }
            s_map += tm.map; s_prep += tm.prep; s_infer += tm.infer; s_post += tm.post;
        }
        const int n = bench - 1;
        std::printf("[bench] 第 1 次(含 CUDA 冷启动): 参考图 %.2f ms | 推理 %.2f ms\n", first_map, first_infer);
        std::printf("[bench] 后 %d 次平均(稳态): 参考图 %.2f ms | 预处理 %.2f ms | 推理(%s) %.2f ms | "
                    "后处理+存盘 %.2f ms | 合计 %.2f ms\n",
                    n, (s_map - first_map) / n, s_prep / bench, runner.provider().c_str(),
                    (s_infer - first_infer) / n, s_post / bench,
                    (s_map + s_prep + s_infer + s_post - first_map - first_infer) / n);
        std::printf("[bench] 稳态纯计算(不含存盘): %.2f ms\n",
                    (s_map - first_map + s_prep + s_infer - first_infer) / n);
        if (profile) {
            RefProfile pr;
            Timing t2;
            process_one(in_path, out_path, e_out, runner, t2, &pr, const_e);
            std::printf("[profile] 参考图细分: split %.2f | blur1(sigma=%.0f) %.2f | blur2 %.2f | blur3 %.2f | "
                        "cbrt %.2f | pool %.2f | mp %.2f | resize %.2f | clamp %.2f  (ms)\n",
                        pr.split, 0.02 * 720, pr.blur1, pr.blur2, pr.blur3, pr.cbrt, pr.pool, pr.mp, pr.resize, pr.clamp);
        }
        return 0;
    }

    Timing tm;
    if (!process_one(in_path, out_path, e_out, runner, tm, nullptr, const_e)) return 1;
    std::printf("完成: %s -> %s | 参考图 %.2f ms | 推理(%s) %.2f ms | 合计 %.2f ms\n",
                in_path.c_str(), out_path.c_str(), tm.map, runner.provider().c_str(), tm.infer,
                tm.map + tm.prep + tm.infer + tm.post);
    return 0;
}
