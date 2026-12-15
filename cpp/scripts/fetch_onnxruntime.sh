#!/usr/bin/env bash
# 下载 ONNX Runtime 的 C++ 预编译包（只有头文件和 .so，不含 Python 绑定）到
#   cpp/third_party/onnxruntime/{include,lib}
# 之后 CMake 会自动找到它，不需要再传 -DORT_ROOT。
#
# 用法:
#   bash scripts/fetch_onnxruntime.sh [版本] [cpu|gpu]
# 例子:
#   bash scripts/fetch_onnxruntime.sh              # 默认 1.19.2 cpu
#   bash scripts/fetch_onnxruntime.sh 1.19.2 gpu   # 需要 CUDA 推理时用 gpu 版
#   GH_PROXY=https://gh-proxy.com/ bash scripts/fetch_onnxruntime.sh   # GitHub 慢/被墙时走镜像
set -euo pipefail

VERSION="${1:-1.19.2}"
VARIANT="${2:-cpu}"
case "$VARIANT" in
    cpu) SUFFIX="" ;;
    gpu) SUFFIX="-gpu" ;;
    *) echo "VARIANT 只能是 cpu 或 gpu（收到: $VARIANT）" >&2; exit 1 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${HERE}/third_party/onnxruntime"
NAME="onnxruntime-linux-x64${SUFFIX}-${VERSION}"
URL="${GH_PROXY:-}https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/${NAME}.tgz"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "下载: $URL"
curl -fL --retry 3 -o "${TMP}/${NAME}.tgz" "$URL"

echo "解压到: $DEST"
rm -rf "$DEST"
mkdir -p "${DEST}"
tar -xzf "${TMP}/${NAME}.tgz" -C "${TMP}"
cp -r "${TMP}/${NAME}/include" "${TMP}/${NAME}/lib" "${DEST}/"

# 校验关键文件
[ -f "${DEST}/include/onnxruntime_cxx_api.h" ] || { echo "缺少头文件" >&2; exit 1; }
ls "${DEST}/lib"/libonnxruntime.so* >/dev/null || { echo "缺少 libonnxruntime.so" >&2; exit 1; }

echo "完成:"
ls -la "${DEST}/lib" | sed 's/^/  /'
echo
echo "注意: lib/ 下的 .so 体积较大（gpu 版可达数百 MB），不要提交到 git（见 .gitignore）。"
