#!/bin/bash
#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MCCL_DIR="$SCRIPT_DIR"
BUILD_DIR="${MCCL_DIR}/build"
BENCHMARK_DIR="$MCCL_DIR/tools/mccl-test"
EXAMPLES_DIR="$MCCL_DIR/examples"

# ------------------------------------------------------------------------------
# 帮助函数
# ------------------------------------------------------------------------------
show_help() {
    cat << EOF
Usage: $0 [Options]

Description:
  Automates the build, test, and packaging process for the MCCL project.
  Supports building the main library, benchmarks (standard & MPI), and 
  generating release archives.

Options:
  Build Actions:
    -l, --compile             Compile the main MCCL library (make clean && make).
    -b, --build_bench         Compile the standard benchmark tools (requires main lib).
    -m, --build_mpi           Compile the benchmark tools with MPI support (requires main lib).
    -e, --build_examples      Compile examples under examples/ (requires main lib).
    -p, --package             Package the build artifacts into a .txz release file.
                              (Automatically includes MPI files if build-mpi exists).

  Configuration:
    -a, --arch <ARCH>         Specify GPU architecture code.
                              Default: 31.
    -v, --version <VER>       Deprecated; package version comes from makefiles/version.mk.
    -x, --mpi_path <PATH>     Specify the installation path for MPI (required for -m).
                              Example: /usr/local/openmpi or /opt/mpich.
    -s, --bench_params <STR>  Extra parameters to append to the benchmark make command.
                              Example: "DEBUG=1" or "OPT_LEVEL=O3".
    -q, --main_params <STR>   Extra parameters to append to the main project make command.
                              (Reserved for future use if main Makefile needs extra args).

  General:
    -h, --help                Display this help message and exit.

Examples:
  # 1. Full build cycle (Lib + Bench + MPI + Package)
  $0 -l -b -m -x /usr/local/openmpi -p

  # 2. Only compile main library and standard benchmark
  $0 -lb

Notes:
  - The script assumes the main library is built before compiling benchmarks.
  - If '-m' is used without '-x', it will attempt to use the system default MPI.
  - Generated packages are placed in: build/pkg/txz/
EOF
}

# ------------------------------------------------------------------------------
# 默认配置
# ------------------------------------------------------------------------------
DO_COMPILE=false
DO_BUILD_BENCH=false
DO_BUILD_EXAMPLES=false
DO_PACKAGE=false
ARCH="31"
VERSION_BASE=""
VERSION_OVERRIDE_SET=false
DO_BUILD_MPI=false
EXTRA_MAIN_PARAMS=""
EXTRA_MAKE_PARAMS=""    # 传递给 benchmark make 的额外参数
MPI_HOME_PATH=""        # MPI 安装路径

# ------------------------------------------------------------------------------
# 参数解析
# ------------------------------------------------------------------------------
TEMP=$(getopt -o lbepha:v:hmx:q:s: \
             --long compile,build_bench,build_examples,package,arch:,version:,help,build_mpi,mpi_path:,mparams:,bench_params: \
             -n 'setup.sh' -- "$@")

if [ $? != 0 ]; then
    echo "Error: Failed to parse command-line options. Use --help for usage." >&2
    exit 1
fi

eval set -- "$TEMP"

while true; do
    case "$1" in
        -l|--compile)
            DO_COMPILE=true
            shift
            ;;
        -b|--build_bench)
            DO_BUILD_BENCH=true
            shift
            ;;
        -e|--build_examples)
            DO_BUILD_EXAMPLES=true
            shift
            ;;
        -p|--package)
            DO_PACKAGE=true
            shift
            ;;
        -a|--arch)
            ARCH="$2"
            shift 2
            ;;
        -v|--version)
            VERSION_BASE="$2"
            VERSION_OVERRIDE_SET=true
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        -m|--build_mpi)
            DO_BUILD_MPI=true 
            shift
            ;;
        -x|--mpi_path)
            MPI_HOME_PATH="$2"
            shift 2
            ;;
        -q|--mparams)
            EXTRA_MAIN_PARAMS="$2"
            shift 2
            ;;
        -s|--bench_params)
            EXTRA_MAKE_PARAMS="$2"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        *)
            echo "Internal error!" >&2
            exit 1
            ;;
    esac
done

# ------------------------------------------------------------------------------
# 函数：编译主工程
# ------------------------------------------------------------------------------
compile_mccl() {
    echo ">>> Starting compilation for MCCL..."
    echo "    Working Directory: $MCCL_DIR"
    
    cd "$MCCL_DIR" || exit 1

    # 执行 clean 和 build
    # 注意：如果 make 失败，set -e (如果在脚本开头启用) 或下面的判断会捕获错误
    make clean
    if [ $? -ne 0 ]; then
        echo "Error: 'make clean' failed."
        exit 1
    fi

    make -j $EXTRA_MAIN_PARAMS
    if [ $? -ne 0 ]; then
        echo "Error: 'make -j' failed. Compilation aborted."
        exit 1
    fi

    echo ">>> Compilation completed successfully."
    echo "    Build artifacts should be in: $BUILD_DIR"
}

# ------------------------------------------------------------------------------
# 辅助函数：检查主库是否已编译
# ------------------------------------------------------------------------------
check_lib_built() {
    if [ ! -d "$BUILD_DIR/lib" ] || [ ! -f "$BUILD_DIR/lib/libmccl.so" ]; then
        # 尝试兼容可能的文件名变化，只要 lib 目录存在且有 .so 文件通常即可
        local lib_found=false
        if compgen -G "$BUILD_DIR/lib/*.so" > /dev/null; then
            lib_found=true
        fi
        
        if [ "$lib_found" = false ]; then
            echo "Error: Main library not found in $BUILD_DIR/lib."
            echo "       Please run with -l (--compile) first to build the main project."
            return 1
        fi
    fi
    return 0
}

# ------------------------------------------------------------------------------
# 函数：编译基准测试 (Benchmark)
# ------------------------------------------------------------------------------
compile_mccl_benchmark() {
    echo ">>> Compiling MCCL Benchmark (Non-MPI)..."
    echo "    Architecture: mp_${ARCH}"
    
    # 1. 依赖检查
    if ! check_lib_built; then
        exit 1
    fi

    local BENCH_BUILD_DIR="$BENCHMARK_DIR/build"
    
    # 2. 进入 benchmark 目录
    if [ ! -d "$BENCHMARK_DIR" ]; then
        echo "Error: Benchmark directory not found: $BENCHMARK_DIR"
        echo "       Please initialize submodules: git submodule update --init --recursive"
        exit 1
    fi
    
    cd "$BENCHMARK_DIR" || exit 1

    # 3. 执行 Make
    # 假设 Makefile 支持 MCCL_HOME 和 GENCODE 变量，参考老工程逻辑
    echo "    Running make in $BENCHMARK_DIR..."
    rm -drf build
    mkdir build
    
    make -j \
         MCCL_HOME="$BUILD_DIR" \
         GENCODE="--cuda-gpu-arch=mp_${ARCH}" \
         $EXTRA_MAKE_PARAMS

    if [ $? -ne 0 ]; then
        echo "Error: Failed to compile MCCL Benchmark."
        exit 1
    fi

    echo ">>> Benchmark compilation completed."
    echo "    Output directory: $BENCH_BUILD_DIR"
}

# ------------------------------------------------------------------------------
# 函数：编译带 MPI 支持的基准测试 (Benchmark with MPI)
# ------------------------------------------------------------------------------
compile_mccl_bench_mpi() {
    echo ">>> Compiling MCCL Benchmark (With MPI)..."
    echo "    Architecture: mp_${ARCH}"
    echo "    MPI Home: ${MPI_HOME_PATH:-'System Default'}"

    # 1. 依赖检查
    if ! check_lib_built; then
        exit 1
    fi

    local BENCH_MPI_BUILD_DIR="$BENCHMARK_DIR/build-mpi"

    # 2. 进入 benchmark 目录
    if [ ! -d "$BENCHMARK_DIR" ]; then
        echo "Error: Benchmark directory not found: $BENCHMARK_DIR"
        echo "       Please initialize submodules: git submodule update --init --recursive"
        exit 1
    fi
    
    cd "$BENCHMARK_DIR" || exit 1

    # 3. 准备构建参数
    local MPI_ARGS=""
    if [ -n "$MPI_HOME_PATH" ]; then
        MPI_ARGS="MPI_HOME=\"$MPI_HOME_PATH\""
    fi

    # 4. 执行 Make
    # 注意：这里指定 BUILDDIR 为 build-mpi 以区分普通版本
    echo "    Running make with MPI support..."
    rm -drf build-mpi
    mkdir build-mpi

    make -j \
         BUILDDIR="build-mpi" \
         MCCL_HOME="$BUILD_DIR" \
         MPI=1 \
         $MPI_ARGS \
         GENCODE="--cuda-gpu-arch=mp_${ARCH}" \
         $EXTRA_MAKE_PARAMS

    if [ $? -ne 0 ]; then
        echo "Error: Failed to compile MCCL Benchmark with MPI."
        exit 1
    fi

    echo ">>> MPI Benchmark compilation completed."
    echo "    Output directory: $BENCH_MPI_BUILD_DIR"
}

# ------------------------------------------------------------------------------
# 函数：编译示例程序 (Examples)
# ------------------------------------------------------------------------------
compile_mccl_examples() {
    echo ">>> Compiling MCCL Examples..."
    echo "    Architecture: mp_${ARCH}"
    echo "    MPI Home: ${MPI_HOME_PATH:-'System Default'}"

    # 1. 依赖检查
    if ! check_lib_built; then
        exit 1
    fi

    if [ ! -d "$EXAMPLES_DIR" ]; then
        echo "Error: Examples directory not found: $EXAMPLES_DIR"
        exit 1
    fi

    # 2. 准备构建参数。默认打开 MPI，确保 MPI-only examples 也会被编译。
    local MPI_ARGS=""
    if [ -n "$MPI_HOME_PATH" ]; then
        MPI_ARGS="MPI_HOME=\"$MPI_HOME_PATH\""
    fi

    local MUSA_HOME_PATH="${MUSA_HOME:-/usr/local/musa}"

    cd "$EXAMPLES_DIR" || exit 1

    echo "    Running make in $EXAMPLES_DIR..."
    make clean \
         MCCL_HOME="$BUILD_DIR" \
         MUSA_HOME="$MUSA_HOME_PATH" \
         MPI=1 \
         $MPI_ARGS

    make -j \
         MCCL_HOME="$BUILD_DIR" \
         MUSA_HOME="$MUSA_HOME_PATH" \
         MPI=1 \
         MCC_GENCODE="--cuda-gpu-arch=mp_${ARCH}" \
         $MPI_ARGS

    if [ $? -ne 0 ]; then
        echo "Error: Failed to compile MCCL Examples."
        exit 1
    fi

    echo ">>> Examples compilation completed."
    echo "    Output directory: $EXAMPLES_DIR"
}

# ------------------------------------------------------------------------------
# 函数：生成版本查询工具
# ------------------------------------------------------------------------------
generate_mccl_version() {
    if [ ! -d "$SCRIPT_DIR/version-query" ]; then
        echo "    Warning: version-query directory not found, skipping mccl_version."
        return 0
    fi

    echo "    Generating mccl_version..."
    local VERSION_QUERY_BUILD_DIR="$BUILD_DIR/version-query-build"
    rm -rf "$VERSION_QUERY_BUILD_DIR"
    cmake -DMUSA_ARCHS="$ARCH" -DCMAKE_INSTALL_PREFIX="$BUILD_DIR" -S "$SCRIPT_DIR/version-query" -B "$VERSION_QUERY_BUILD_DIR"
    cmake --build "$VERSION_QUERY_BUILD_DIR"
    cmake --install "$VERSION_QUERY_BUILD_DIR"

    if [ ! -f "$BUILD_DIR/bin/mccl_version" ]; then
        echo "Error: Failed to generate $BUILD_DIR/bin/mccl_version."
        exit 1
    fi
}

# ------------------------------------------------------------------------------
# 函数：打包发布
# ------------------------------------------------------------------------------
package_release() {
    echo ">>> Starting packaging process..."

    # 1. 检查构建目录是否存在
    if [ ! -d "$BUILD_DIR" ]; then
        echo "Error: Build directory does not exist: $BUILD_DIR"
        echo "       Please run with -l (--compile) first."
        exit 1
    fi

    if [ "$VERSION_OVERRIDE_SET" = true ]; then
        echo "    Warning: -v/--version is deprecated for packaging; using makefiles/version.mk."
    fi

    # 2. 直接复用 pkg/txz 的打包逻辑；包内容规则在 pkg/txz/create_txz.sh.in 中维护。
    make -C "$MCCL_DIR/pkg/txz" build \
         BUILDDIR="$BUILD_DIR" \
         MCC_GENCODE="--cuda-gpu-arch=mp_${ARCH}" \
         MCCL_PACKAGE_ARCH="$ARCH"

    PKG_NAME="$(cd "$BUILD_DIR" && bash txz/create_txz.sh --print-name)"
    if [ -z "$PKG_NAME" ]; then
        echo "Error: Failed to derive package name from pkg/txz/create_txz.sh."
        exit 1
    fi

    echo ">>> Packaging completed successfully."
    echo "    Output file: $BUILD_DIR/pkg/txz/${PKG_NAME}.txz"
}

if [ "${DO_COMPILE}" = false ] && [ "${DO_BUILD_BENCH}" = false ] && [ "${DO_BUILD_MPI}" = false ] && [ "${DO_BUILD_EXAMPLES}" = false ] && [ "${DO_PACKAGE}" = false ]; then
    echo "No action specified. Use -h for help."
    echo "Use --help for more information."
    exit 0
fi

set -e

if [ "${DO_COMPILE}" = true ]; then
    compile_mccl
fi

if [ "${DO_BUILD_BENCH}" = true ]; then
    compile_mccl_benchmark
fi

if [ "${DO_BUILD_MPI}" = true ]; then
    compile_mccl_bench_mpi
fi

if [ "${DO_BUILD_EXAMPLES}" = true ]; then
    compile_mccl_examples
fi

if [ "${DO_PACKAGE}" = true ]; then
    package_release
fi

echo ">>> All requested tasks completed successfully."
