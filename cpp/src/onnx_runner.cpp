#include "onnx_runner.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>

#ifdef CUDI_CUDA_LIB_DIRS_STR
#include <dirent.h>
#include <dlfcn.h>
#endif

namespace {

// 把 -DCUDI_CUDA_LIB_DIRS 给出的目录里的 .so 以 RTLD_GLOBAL 预加载。
// 目的：ONNX Runtime 的 CUDA provider 是运行时 dlopen 的，它解析依赖时用不到
// 可执行文件的 RUNPATH，所以需要提前把 CUDA 库载入全局符号表。
void preload_cuda_libs() {
#ifdef CUDI_CUDA_LIB_DIRS_STR
    const std::string all = CUDI_CUDA_LIB_DIRS_STR;
    size_t pos = 0;
    while (pos <= all.size()) {
        const size_t sep = all.find('|', pos);
        const std::string dir = all.substr(pos, sep == std::string::npos ? std::string::npos : sep - pos);
        if (!dir.empty()) {
            if (DIR* d = opendir(dir.c_str())) {
                while (dirent* e = readdir(d)) {
                    const std::string f = e->d_name;
                    if (f.find(".so") != std::string::npos)
                        dlopen((dir + "/" + f).c_str(), RTLD_NOW | RTLD_GLOBAL);
                }
                closedir(d);
            }
        }
        if (sep == std::string::npos) break;
        pos = sep + 1;
    }
#endif
}

}  // namespace

struct OnnxRunner::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "cudi"};
    Ort::SessionOptions opts;
    std::unique_ptr<Ort::Session> session;

    // 张量复用缓冲（避免每次推理重新分配）
    std::vector<int64_t> x_shape, e_shape, out_shape;
    std::vector<Ort::Value> inputs;
    std::vector<const char*> in_names{"x", "e"};
    std::vector<const char*> out_names{"out"};
    std::vector<int64_t> out_dims;
};

OnnxRunner::OnnxRunner(const std::string& model_path, bool use_gpu, int threads) : impl_(new Impl) {
    impl_->opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (threads > 0) impl_->opts.SetIntraOpNumThreads(threads);

    if (use_gpu) {
#ifdef CUDI_USE_CUDA
        try {
            preload_cuda_libs();
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            impl_->opts.AppendExecutionProvider_CUDA(cuda);
            provider_ = "CUDA";
        } catch (const std::exception& e) {
            std::cerr << "[warn] CUDA provider 不可用, 退回 CPU: " << e.what() << std::endl;
            provider_ = "CPU";
        }
#else
        std::cerr << "[warn] 编译时未开启 CUDA (CUDI_USE_CUDA=OFF), 使用 CPU 推理" << std::endl;
        provider_ = "CPU";
#endif
    } else {
        provider_ = "CPU";
    }

    impl_->session.reset(new Ort::Session(impl_->env, model_path.c_str(), impl_->opts));
}

OnnxRunner::~OnnxRunner() = default;

void OnnxRunner::run(const float* x, const float* e, float* out, int H, int W) {
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    const std::array<int64_t, 4> xs{1, 3, H, W};
    const std::array<int64_t, 4> es{1, 1, H, W};

    std::vector<Ort::Value> inputs;
    inputs.push_back(Ort::Value::CreateTensor<float>(
        mem, const_cast<float*>(x), static_cast<size_t>(3) * H * W, xs.data(), xs.size()));
    inputs.push_back(Ort::Value::CreateTensor<float>(
        mem, const_cast<float*>(e), static_cast<size_t>(H) * W, es.data(), es.size()));

    auto outputs = impl_->session->Run(Ort::RunOptions{nullptr},
                                      impl_->in_names.data(), inputs.data(), inputs.size(),
                                      impl_->out_names.data(), 1);

    const float* src = outputs[0].GetTensorData<float>();
    const size_t n = static_cast<size_t>(3) * H * W;
    std::memcpy(out, src, n * sizeof(float));
}
