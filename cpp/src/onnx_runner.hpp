// ONNX Runtime 推理封装：跑导出的学生网络 cpp/student.onnx
//   输入  x : (1,3,H,W) float32  RGB [0,1]   (CHW 顺序)
//         e : (1,1,H,W) float32  参考图 E
//   输出  out : (1,3,H,W) float32  增强图
#pragma once

#include <memory>
#include <string>
#include <vector>

class OnnxRunner {
public:
    // use_gpu=true 时优先 CUDAExecutionProvider（失败自动退回 CPU）
    OnnxRunner(const std::string& model_path, bool use_gpu, int threads = 0);
    ~OnnxRunner();

    OnnxRunner(const OnnxRunner&) = delete;
    OnnxRunner& operator=(const OnnxRunner&) = delete;

    const std::string& provider() const { return provider_; }

    // x: 3*H*W (CHW, RGB), e: H*W, out: 3*H*W
    void run(const float* x, const float* e, float* out, int H, int W);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string provider_;
};
