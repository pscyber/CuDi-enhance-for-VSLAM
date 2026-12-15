cmake_minimum_required(VERSION 3.16)
project(cudi_enhance CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
option(CUDI_NATIVE "编译时加 -march=native（本机跑更快，但产物只在本机 CPU 上可用）" OFF)

# ---------------------------------------------------------------------------
# OpenCV（C++ 开发包）
#   Ubuntu/Debian : sudo apt install libopencv-dev
#   conda         : conda install -c conda-forge libopencv cmake pkg-config
#   找不到时手动指定 : -DOpenCV_DIR=/path/to/lib/cmake/opencv4
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# ---------------------------------------------------------------------------
# ONNX Runtime（C++ 预编译包，只提供 .h + .so）
#   优先级：-DORT_ROOT=... > 环境变量 ORT_ROOT > cpp/third_party/onnxruntime
#   获取方式见 scripts/fetch_onnxruntime.sh 或 README
# ---------------------------------------------------------------------------
set(ORT_ROOT "" CACHE PATH "ONNX Runtime 根目录（含 include/ 和 lib/）")
if(NOT ORT_ROOT)
    if(DEFINED ENV{ORT_ROOT})
        set(ORT_ROOT "$ENV{ORT_ROOT}")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include/onnxruntime_cxx_api.h")
        set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
    endif()
endif()

if(NOT ORT_ROOT OR NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "找不到 ONNX Runtime。请先下载 C++ 预编译包：\n"
        "  bash scripts/fetch_onnxruntime.sh            # 默认版本 1.19.2 (CPU)\n"
        "  bash scripts/fetch_onnxruntime.sh 1.19.2 gpu # 需要 GPU 时用 gpu 版\n"
        "或用 -DORT_ROOT=/path/to/onnxruntime-linux-x64-1.19.2 指定已有目录。")
endif()

find_library(ORT_LIB NAMES onnxruntime PATHS "${ORT_ROOT}/lib" NO_DEFAULT_PATH)
if(NOT ORT_LIB)
    message(FATAL_ERROR "在 ${ORT_ROOT}/lib 下找不到 libonnxruntime.so")
endif()

option(CUDI_USE_CUDA
       "运行时尝试启用 ONNX Runtime 的 CUDA Execution Provider（需要 ORT 的 gpu 版 + CUDA 运行库）" ON)

set(CUDI_CUDA_LIB_DIRS "" CACHE STRING
    "可选的 CUDA 运行库目录（分号分隔），会被写进可执行文件的 RUNPATH，免去设置 LD_LIBRARY_PATH")

# ---------------------------------------------------------------------------
add_executable(cudi_enhance
    src/main.cpp
    src/reference_map.cpp
    src/onnx_runner.cpp
)

target_include_directories(cudi_enhance PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    "${ORT_ROOT}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(cudi_enhance PRIVATE ${OpenCV_LIBS} ${ORT_LIB})

if(CUDI_USE_CUDA)
    target_compile_definitions(cudi_enhance PRIVATE CUDI_USE_CUDA=1)
    if(CUDI_CUDA_LIB_DIRS)
        # 传给 C++：启动时 dlopen(RTLD_GLOBAL) 这些目录里的 .so，
        # 这样 ORT 的 CUDA provider 在 dlopen 时能解析到 CUDA 依赖（RUNPATH 对 dlopen 无效）
        string(REPLACE ";" "|" _cuda_dirs_str "${CUDI_CUDA_LIB_DIRS}")
        target_compile_definitions(cudi_enhance PRIVATE CUDI_CUDA_LIB_DIRS_STR="${_cuda_dirs_str}")
    endif()
endif()
target_link_libraries(cudi_enhance PRIVATE ${CMAKE_DL_LIBS})

if(CUDI_NATIVE)
    target_compile_options(cudi_enhance PRIVATE -march=native)
endif()

# ---- RPATH：把 ORT / OpenCV / 可选 CUDA 的库目录写进 RUNPATH，
#      这样 build 目录和 install 之后都不需要设置 LD_LIBRARY_PATH ----
set(_rpath_dirs "${ORT_ROOT}/lib")
# OpenCV 的库目录（OpenCV_LIBS 在部分发行版里是库名而不是路径，所以按常见布局探测）
foreach(_d "${OpenCV_INSTALL_PATH}/lib" "${OpenCV_INSTALL_PATH}/lib64"
           "${OpenCV_INSTALL_PATH}/${CMAKE_LIBRARY_ARCHITECTURE}")
    if(EXISTS "${_d}")
        list(APPEND _rpath_dirs "${_d}")
    endif()
endforeach()
# 若 OpenCV_LIBS 里给的是绝对路径，也一并加上
foreach(_lib ${OpenCV_LIBS})
    if(IS_ABSOLUTE "${_lib}")
        get_filename_component(_d "${_lib}" DIRECTORY)
        list(APPEND _rpath_dirs "${_d}")
    endif()
endforeach()
if(CUDI_USE_CUDA)
    foreach(_d ${CUDI_CUDA_LIB_DIRS})
        list(APPEND _rpath_dirs "${_d}")
    endforeach()
endif()
list(REMOVE_DUPLICATES _rpath_dirs)
# 注意：CMake 的 RPATH 属性要的是**分号分隔的列表**，不能自己拼成冒号串
set_target_properties(cudi_enhance PROPERTIES
    BUILD_RPATH "${_rpath_dirs}"
    INSTALL_RPATH "${_rpath_dirs}"
)

# ---------------------------------------------------------------------------
# install: 生成 <prefix>/bin/cudi_enhance 和 <prefix>/share/cudi_enhance/student.onnx
#   （RPATH 已指向 OpenCV / ORT 的库目录，装完即可直接运行）
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS cudi_enhance RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/student.onnx"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/cudi_enhance)

message(STATUS "OpenCV           : ${OpenCV_VERSION} (${OpenCV_INSTALL_PATH})")
message(STATUS "ONNX Runtime     : ${ORT_ROOT}")
message(STATUS "CUDA 尝试         : ${CUDI_USE_CUDA}")
