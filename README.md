# CuDi-Enhance (C++ 推理)

[![repo](https://img.shields.io/badge/github-pscyber%2FCuDi--enhance--for--VSLAM-blue)](https://github.com/pscyber/CuDi-enhance-for-VSLAM)

> 仓库地址：<https://github.com/pscyber/CuDi-enhance-for-VSLAM>　·　问题反馈：[Issues](https://github.com/pscyber/CuDi-enhance-for-VSLAM/issues)

## Overview

This project is a standalone C++ inference implementation built upon
[CuDi](https://github.com/Li-Chongyi/CuDi) (Curve Distillation for Efficient and
Controllable Exposure Adjustment, TPAMI 2026), extended with an original adaptive
target-map generation scheme.

### Demo

<!-- 把 video 拖进 GitHub 网页里的 README 编辑器, 会得到 https://github.com/user-attachments/assets/<uuid> 这样的链接, 替换下面这一行即可 -->

DEMO_VIDEO_PLACEHOLDER

*2×2 comparison, same CuDi student network, only the exposure condition map differs:*
**top-left** fixed `E = 0.2` (darkening) · **top-right** fixed `E = 0.5` ·
**bottom-left** fixed `E = 0.8` (brightening) · **bottom-right** **ours** (automatic per-pixel
target map). The fixed constants brighten or darken the whole frame uniformly, while ours adapts
the exposure target per pixel and region.

### Motivation

CuDi conditions its curve estimation on a **condition exposure map**, and in the original
implementation that map is a single **global constant** (e.g. 0.65 for underexposure
correction, 0.2 for overexposure correction) that has to be chosen **manually** for each
input image. Inside a real-time **VSLAM** pipeline this is a real limitation: every frame
would need a hand-picked exposure value, and a single constant cannot follow a scene whose
regions are over- and under-exposed at the same time.

### Our approach: automatic, per-pixel target exposure map

Instead of one global constant, we synthesise the target exposure map for every frame
automatically:

- **Retinex-based illumination decomposition** — a multi-scale Retinex (MSR) model separates
  the illumination component from the frame, giving a low-frequency lighting field that is
  independent of surface reflectance.
- **Grid-based illumination smoothing** — the illumination is pooled into a 50×50 grid, where
  neighbouring cells exchange information through iterative message passing, so the field
  varies smoothly across the image.
- **Per-pixel target derivation** — the smoothed illumination is spatially upsampled and
  inverted into an exposure target (`E = clamp(1 − L, 0.2, 0.8)`). Every pixel therefore gets
  **its own target value** instead of sharing one global constant: dark regions are assigned
  large exposure values, well-exposed or bright regions small ones.

This gives **online, adaptive reference-map setting** — no manual tuning, no per-frame user
interaction.

### Results

- Effective correction for **over-exposed**, **under-exposed**, and **mixed (simultaneously
  over- and under-exposed)** images: the local per-pixel target brightens dark regions
  without blowing out the bright ones.
- Helps maintain the **accuracy of visual SLAM**, since illumination is normalised
  consistently across frames rather than being governed by one hand-set global value.

### Deployment

- Written in **C++** with **ONNX Runtime** (the student network is exported to ONNX) and
  OpenCV — **no Python, no PyTorch** needed at inference time.
- **CUDA-accelerated**, with automatic fallback to CPU when no GPU is available.
- **~15 ms of pure computation per 720×1080 frame** (reference map ≈ 7 ms, preprocessing
  ≈ 4 ms, network inference ≈ 4 ms), fitting the frame budget of a real-time VSLAM pipeline.
- A single self-contained binary mapping an input RGB frame to an enhanced frame, so it is
  **plug-and-play for any VSLAM front-end** (feature-based or direct).

---

## 中文说明


[Cudi](https://arxiv.org/abs/2207.14273)（TPAMI 2026，*CuDi: Curve Distillation for Efficient and Controllable Exposure Adjustment*）的**纯 C++ 推理实现**：
输入一张照片 → 快速算出**参考图（曝光条件图 E）** → 原图 + E 送入 [ONNX](https://onnx.ai/) 的学生网络 → 输出增强图。

- 只做推理（不含训练），不需要 PyTorch、不需要 Python
- 依赖只有 **OpenCV** 和 **ONNX Runtime**
- 一张 720×1080 的图，**纯计算约 15 ms**（参考图 7 ms + 预处理 4 ms + 推理 4 ms）
- 支持单张图、整目录批量、CPU / CUDA

---

## 目录结构

```text
.
├── README.md                      本文件
├── LICENSE
└── cpp/
    ├── CMakeLists.txt             构建配置（自动探测 OpenCV / ONNX Runtime）
    ├── student.onnx               学生网络（MulAddModel, 1/4 下采样，22 KB）
    ├── export_onnx.py             从上游 CuDi 的 student.pth 重新导出 ONNX（可选，需要 PyTorch）
    ├── scripts/
    │   └── fetch_onnxruntime.sh   下载 ONNX Runtime C++ 预编译包
    └── src/
        ├── reference_map.{hpp,cpp} 参考图 E：光照 → 网格 → 交互 → 上采样 → E
        ├── onnx_runner.{hpp,cpp}   ONNX Runtime 封装（CUDA 优先，自动回退 CPU）
        └── main.cpp                命令行入口
```

## 环境需求

| 依赖 | 版本 | 说明 | 安装 |
|---|---|---|---|
| C++ 编译器 | C++17（GCC 9+ / Clang 10+） | 构建 | `sudo apt install build-essential` |
| CMake | ≥ 3.16 | 构建 | `sudo apt install cmake` |
| OpenCV | 4.x（core / imgproc / imgcodecs） | 图像读写、resize、高斯模糊 | `sudo apt install libopencv-dev` |
| ONNX Runtime | ≥ 1.17（推荐 1.19.2） | 跑 ONNX 模型 | 见下方脚本（**不要用 pip 装 onnxruntime**） |
| CUDA + cuDNN | CUDA 12 / cuDNN 9（**可选**） | 只有 GPU 推理才需要；没有就用 CPU | `sudo apt install nvidia-cuda-toolkit` 或装官方 CUDA |

不用 apt 的话，conda（或 mamba）也能提供 OpenCV 和 cmake：

```bash
conda install -c conda-forge libopencv cmake gxx_linux-64
```

## 构建

```bash
git clone https://github.com/pscyber/CuDi-enhance-for-VSLAM.git
cd CuDi-enhance-for-VSLAM/cpp

# 1) 下载 ONNX Runtime 的 C++ 预编译包（只有头文件和 .so）到 cpp/third_party/onnxruntime/
bash scripts/fetch_onnxruntime.sh              # 默认 1.19.2 CPU 版
# bash scripts/fetch_onnxruntime.sh 1.19.2 gpu # 需要 GPU 推理时用 gpu 版

# 2) 编译
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
```

产物：`cpp/build/cudi_enhance`。

> GitHub 直连慢或被墙时，可以走镜像下载：
> `GH_PROXY=https://gh-proxy.com/ bash scripts/fetch_onnxruntime.sh`
> 也可以自己从 <https://github.com/microsoft/onnxruntime/releases> 下载 `onnxruntime-linux-x64-1.19.2.tgz`，解压后把 `include/` 和 `lib/` 放进 `cpp/third_party/onnxruntime/`。

**可选 CMake 开关**

| 开关 | 默认 | 说明 |
|---|---|---|
| `-DORT_ROOT=/path/to/onnxruntime` | 自动找 `cpp/third_party/onnxruntime` | ONNX Runtime 目录（含 `include/`、`lib/`；也可用环境变量 `ORT_ROOT`） |
| `-DOpenCV_DIR=/path/lib/cmake/opencv4` | 自动 | OpenCV 装在非标准位置时指定（conda 装的通常是 `$CONDA_PREFIX/lib/cmake/opencv4`） |
| `-DCUDI_USE_CUDA=ON/OFF` | `ON` | 是否尝试启用 CUDA provider；用 CPU 版 ORT 或没有 GPU 时它会自动退回 CPU |
| `-DCUDI_CUDA_LIB_DIRS="dir1;dir2"` | 空 | CUDA 运行库不在系统动态库路径里时（例如 pip/conda 装的 `nvidia/*/lib`）填这里，程序启动时会预加载 |
| `-DCUDI_NATIVE=ON` | `OFF` | 加 `-march=native`（本机更快，但产物不能跨 CPU 型号通用） |

**安装到系统路径（可选）**

```bash
cmake --install . --prefix /usr/local
# -> /usr/local/bin/cudi_enhance 与 /usr/local/share/cudi_enhance/student.onnx
```

构建时已把 OpenCV / ONNX Runtime（以及可选的 CUDA）库目录写进可执行文件的 `RUNPATH`，**不需要设置 `LD_LIBRARY_PATH`**。

## 运行

```bash
# 单张图
./cpp/build/cudi_enhance input.jpg output.png

# 单张图 + 同时保存参考图 E（8bit png, round(E*255)，无任何拉伸）
./cpp/build/cudi_enhance input.jpg output.png --e-out E.png

# 整个目录（输出文件名为 <原名>.png）
./cpp/build/cudi_enhance 输入目录 输出目录 --e-out 参考图目录

# 不用自适应参考图，改用固定常数曝光 E（0.2 = 压暗 / 0.8 = 提亮）
./cpp/build/cudi_enhance 输入目录 输出目录 --const 0.65
```

**选项**

| 选项 | 说明 |
|---|---|
| `--model <path>` | 学生网络 ONNX。默认自动查找：`CUDI_MODEL` 环境变量 → 可执行文件同目录 → `../share/cudi_enhance/` → `../student.onnx` → 当前目录 |
| `--e-out <path>` | 同时输出参考图 E；目录模式下按目录处理 |
| `--const <v>` | 改用常数曝光图（`0.2` 压暗、`0.5` 中性、`0.8` 提亮），不计算参考图 |
| `--cpu` | 强制 CPU 推理（默认优先 CUDA） |
| `--bench <N>` | 单张图重复 N 次，打印冷启动 / 稳态各阶段耗时 |
| `--profile` | 打印参考图各子步骤耗时（需配合 `--bench`） |
| `--quiet` | 目录模式下不打印进度 |
| `--help` | 帮助 |

**输入输出约定**

- 支持 `.png .jpg .jpeg .bmp .tif .tiff`；目录模式只扫这一层（不递归），输出统一为 `<原名>.png`
- 读图转 RGB、float32、除以 255；参考图 E 在**原尺寸**上计算，然后与图像一起从左上角**裁剪到 16 的倍数**（如 1080×720 → 1072×720）；输出即裁剪后的尺寸
- 输出写 PNG 时 `clamp[0,1]` 后 `×255` 取整

## 参考图 E 的算法

与仓库里对应的 Python 参考实现逐步骤一致：

1. 亮度图 `lum = max(R, G, B)`
2. 三次高斯，`σ = {0.02, 0.08, 0.25} × min(H,W)`；高斯是低通的，所以按 `σ<5 → 原分辨率 / σ<25 → 1/2 / σ<100 → 1/4 / 否则 1/16` 先降采样再插回。与全程全分辨率的精确高斯相比，最终 E 的最大差异 ≤0.004（约 8bit 的 1 级）
3. `L = cbrt(b₁·b₂·b₃)` —— 等权多尺度 Retinex（MSR）光照分量的几何平均
4. **50×50 网格**：像素 `(y,x)` 归属 `(y·50/H, x·50/W)` 的格子，每格取均值
5. **网格交互**（FieldScale 式 Message Passing）7 次：每格 ← 自身 + 网格内 8 邻域的均值，得到平滑过渡的亮度场
6. 双线性上采样回原尺寸，`E = clamp(1 − L, 0.2, 0.8)`

> E 的语义：光照越暗 → `1−L` 越大 → 提亮越多；`[0.2, 0.8]` 是 CuDi 训练时曝光条件的取值范围。
> 也可以不用自适应参考图，直接给常数 E（`--const`），即论文里 "Ours-auto" 的做法（欠曝 0.65 / 过曝 0.2）。

## 性能

实测（RTX 5060 Ti + 28 核 CPU，输入 720×1080，`--bench 5`）：

| 阶段 | 耗时 |
|---|---|
| 参考图 E（三次高斯 + 网格 + 交互 + 上采样） | **~7 ms** |
| └ 三通道取最大 | 0.3 ms |
| └ 三次高斯（σ=14.4 / 57.6 / 180） | 2.0 / 1.5 / 1.2 ms |
| └ `cbrt` 几何平均 | 0.6 ms |
| └ 网格池化 + 交互 + 上采样 | 0.7 ms |
| 预处理（裁剪 + 转 CHW） | ~4 ms |
| 学生网络推理（CUDA） | ~4 ms |
| 学生网络推理（CPU，对照） | ~60 ms |
| **纯计算（不含读写文件）** | **~15 ms** |

- 进程里**第一次**推理会多出约 0.4 s 的 CUDA 冷启动（加载 cuDNN、建 CUDA context）。批量模式下后续每张就是上表的数。
- 参考图 E 可以单独反复用 `--profile` 看各子步骤。
- 数值一致性：ONNX 与 PyTorch 输出最大差 3e-6；C++ 版与 PyTorch 链路的增强图最大差 ≤1/255（PSNR 约 65 dB）。

## 常见问题

| 现象 | 原因 / 解决 |
|---|---|
| `error while loading shared libraries: libonnxruntime.so...` | 找到的 ONNX Runtime 与链接时不是同一份；重新 `cmake ..`（确保 `ORT_ROOT`/`third_party/onnxruntime` 正确）后再 `cmake --build .`。构建时已把库目录写进 RUNPATH，正常不需要 `LD_LIBRARY_PATH` |
| 打印 `推理(CPU)` 而期望 CUDA | 用的是 CPU 版 ONNX Runtime（`fetch_onnxruntime.sh` 默认 cpu），或 CUDA 运行库找不到。换 gpu 版 ORT；CUDA 库不在系统路径时用 `-DCUDI_CUDA_LIB_DIRS` |
| `找不到 student.onnx` | 用 `--model` 指定，或把 `student.onnx` 放到可执行文件同目录，或设 `CUDI_MODEL` |
| 单张图耗时几百 ms | 进程内第一次的 CUDA 冷启动；用 `--bench 5` 看稳态，或保持进程常驻逐帧处理 |
| 想重新导出 ONNX | `python cpp/export_onnx.py --weights /path/to/student.pth --verify`（需要 PyTorch；`student.pth` 来自上游 CuDi 仓库） |

## 许可

本项目的推理代码基于 **[CuDi](https://github.com/li-chongyi/CuDi)**（*CuDi: Curve Distillation for Efficient and Controllable Exposure Adjustment*，TPAMI 2026，Li, Guo, Feng, Zhou, Loy）。上游仓库声明**仅限非商业学术研究使用**（Attribution-NonCommercial 4.0），因此本仓库同样只可用于非商业研究；使用其权重/模型的衍生产品也受该限制。商用请联系上游作者（lichongyi25@gmail.com / guochunle@nankai.edu.cn）。

第三方依赖：[OpenCV](https://opencv.org/)（Apache-2.0）、[ONNX Runtime](https://onnxruntime.ai/)（MIT）。

## 引用

```bibtex
@article{li2026cudi,
  title={CuDi: Curve Distillation for Efficient and Controllable Exposure Adjustment},
  author={Li, Chongyi and Guo, Chunle and Feng, Ruicheng and Zhou, Shangchen and Loy, Chen Change},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2026},
  publisher={IEEE}
}
```

另外用到（网格交互的 Message Passing 思路）：*Fieldscale: Locality-Aware Field-based Adaptive Rescaling for Thermal Infrared Image*, Gil, Jeon, Kim, RA-L 2024。

## 作者

- GitHub: [@pscyber](https://github.com/pscyber)
- 问题与建议：欢迎提 [Issue](https://github.com/pscyber/CuDi-enhance-for-VSLAM/issues)
