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
BUILD_ARCHS_FILE="$BUILD_DIR/obj/device/build_archs"
BENCH_ARCHS_FILE="$BUILD_DIR/obj/device/mccl_test_archs"
BENCH_MPI_ARCHS_FILE="$BUILD_DIR/obj/device/mccl_test_mpi_archs"
EXAMPLES_ARCHS_FILE="$BUILD_DIR/obj/device/examples_archs"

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
    -a, --arch <ARCHS>        Specify GPU architecture code(s), separated by
                              commas or semicolons (31, 32, 42, 43). Default: 31,32.
                              This option only affects -l/--compile. Other
                              actions read the architecture set recorded by the
                              last successful -l build.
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
  - -b, -m, -e and -p ignore -a and read the architecture set recorded by the
    last successful main-library build. If -a is present, a warning is printed.
    Benchmark and example binaries are compiled for every recorded architecture.
  - If the main-library architecture record is missing, -b, -m, -e and -p stop
    and require a successful -l build. -p also rejects missing or mismatched
    benchmark/example architecture records instead of packaging stale binaries.
  - MCCL_BUILD_JOBS controls parallel make jobs for MCCL, benchmark and package
    builds. Default: 8. Set it explicitly on constrained CI/build nodes.
  - MCCL_EXAMPLES_JOBS controls parallel make jobs for the examples build.
    Default: the value of MCCL_BUILD_JOBS. CI uses 1 because example targets
    share generated objects.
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
ARCH_LIST="31 32"
ARCH_OPTION_SET=false
MCCL_BUILD_JOBS="${MCCL_BUILD_JOBS:-8}"
MCCL_EXAMPLES_JOBS="${MCCL_EXAMPLES_JOBS:-${MCCL_BUILD_JOBS}}"
VERSION_BASE=""
VERSION_OVERRIDE_SET=false
DO_BUILD_MPI=false
EXTRA_MAIN_PARAMS=""
EXTRA_MAKE_PARAMS=""    # 传递给 benchmark make 的额外参数
MPI_HOME_PATH=""        # MPI 安装路径

validate_positive_integer() {
    local name="$1"
    local value="$2"
    case "$value" in
        ''|*[!0-9]*|0)
            echo "Error: ${name} must be a positive integer, got '${value}'." >&2
            exit 1
            ;;
    esac
}

validate_positive_integer "MCCL_BUILD_JOBS" "$MCCL_BUILD_JOBS"
validate_positive_integer "MCCL_EXAMPLES_JOBS" "$MCCL_EXAMPLES_JOBS"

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
            ARCH_LIST="$(printf '%s' "$2" | tr ',;' '  ')"
            ARCH_OPTION_SET=true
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
# 函数：将用户架构参数转换为 Make 使用的架构名并校验
# ------------------------------------------------------------------------------
device_archs_from_args() {
    local device_archs=""
    local arch
    local seen_archs=""
    for arch in $ARCH_LIST; do
        case "$arch" in
            31|32|42|43)
                case " $seen_archs " in
                    *" $arch "*) continue ;;
                esac
                seen_archs="${seen_archs:+${seen_archs} }${arch}"
                device_archs="${device_archs:+${device_archs} }mp_${arch}"
                ;;
            *) echo "Error: unsupported MCCL architecture '$arch'; expected 31, 32, 42 or 43." >&2; return 1 ;;
        esac
    done
    if [ -z "$device_archs" ]; then
        echo "Error: at least one MCCL architecture is required." >&2
        return 1
    fi
    printf '%s' "$device_archs"
}

# ------------------------------------------------------------------------------
# 函数：读取并规范化架构记录
# ------------------------------------------------------------------------------
read_device_arch_record() {
    local record_file="$1"
    local product="$2"
    local rebuild_hint="$3"
    local arch
    local device_archs=""

    if [ ! -f "$record_file" ]; then
        echo "Error: Architecture record for ${product} not found: $record_file" >&2
        echo "       Run '${rebuild_hint}' first." >&2
        return 1
    fi

    for arch in $(cat "$record_file"); do
        case "$arch" in
            mp_31|mp_32|mp_42|mp_43) ;;
            *)
                echo "Error: invalid architecture '$arch' in $record_file." >&2
                return 1
                ;;
        esac

        case " $device_archs " in
            *" $arch "*) ;;
            *) device_archs="${device_archs:+${device_archs} }${arch}" ;;
        esac
    done

    if [ -z "$device_archs" ]; then
        echo "Error: Build architecture record is empty: $record_file" >&2
        return 1
    fi

    printf '%s\n' "$device_archs" | tr ' ' '\n' | sort | tr '\n' ' ' | sed 's/ $//'
}

read_built_device_archs() {
    read_device_arch_record "$BUILD_ARCHS_FILE" "the MCCL library" \
        "$0 -l [-a 31|32|42|43|31,32]"
}

write_device_arch_record() {
    local record_file="$1"
    local device_archs="$2"

    mkdir -p "$(dirname "$record_file")"
    printf '%s\n' "$device_archs" > "$record_file.tmp"
    mv "$record_file.tmp" "$record_file"
}

check_product_arch_record() {
    local record_file="$1"
    local product="$2"
    local rebuild_hint="$3"
    local product_archs

    product_archs="$(read_device_arch_record "$record_file" "$product" "$rebuild_hint")" || return 1
    if [ "$product_archs" != "$BUILT_DEVICE_ARCHS" ]; then
        echo "Error: ${product} were built for ${product_archs}, but MCCL was built for ${BUILT_DEVICE_ARCHS}." >&2
        echo "       Run '$0 -l [-a 31|32|42|43|31,32]' to keep the intended library architecture, then run '${rebuild_hint}'." >&2
        return 1
    fi
}

has_example_binaries() {
    find "$EXAMPLES_DIR" -type f -perm -111 \
        ! -name "*.o" \
        ! -name "*.sh" \
        ! -name "*.cc" \
        ! -name "*.cu" \
        ! -name "*.h" \
        ! -name "Makefile" \
        ! -path "*/.git/*" \
        -print -quit | grep -q .
}

check_packaged_product_archs() {
    if [ -d "$BENCHMARK_DIR/build" ]; then
        check_product_arch_record "$BENCH_ARCHS_FILE" "the mccl-test binaries" "$0 -b" || return 1
    fi
    if [ -d "$BENCHMARK_DIR/build-mpi" ]; then
        check_product_arch_record "$BENCH_MPI_ARCHS_FILE" "the MPI mccl-test binaries" "$0 -m" || return 1
    fi
    if has_example_binaries; then
        check_product_arch_record "$EXAMPLES_ARCHS_FILE" "the example binaries" "$0 -e" || return 1
    fi
}

arch_list_from_device_archs() {
    local arch
    local arch_list=""

    for arch in $1; do
        arch_list="${arch_list:+${arch_list} }${arch#mp_}"
    done
    printf '%s' "$arch_list"
}

package_archs_from_device_archs() {
    local arch
    local package_archs=""

    for arch in $1; do
        package_archs="${package_archs:+${package_archs};}${arch}"
    done
    printf '%s' "$package_archs"
}

arch_key_from_device_archs() {
    printf '%s' "$1" | tr ' ' '_'
}

gencode_flags_from_device_archs() {
    local arch
    local flags=""

    for arch in $1; do
        flags="${flags:+${flags} }--cuda-gpu-arch=${arch}"
    done
    printf '%s' "$flags"
}

load_built_archs() {
    BUILT_DEVICE_ARCHS="$(read_built_device_archs)" || return 1
    BUILT_ARCH_LIST="$(arch_list_from_device_archs "$BUILT_DEVICE_ARCHS")"
    BUILT_PRIMARY_ARCH="${BUILT_ARCH_LIST%% *}"
    BUILT_GENCODE_FLAGS="$(gencode_flags_from_device_archs "$BUILT_DEVICE_ARCHS")"
}

print_build_arch_usage() {
    local action="$1"
    local arch_list="$2"
    local display_archs

    display_archs="$(printf '%s' "$arch_list" | tr ' ' ',')"

    if [ "$ARCH_OPTION_SET" = true ]; then
        echo "WARNING: -a/--arch only affects -l/--compile; ignoring it for ${action}. MCCL was compiled with arch ${display_archs}." >&2
    else
        echo "    MCCL compiled architecture: ${display_archs}"
    fi
}

# ------------------------------------------------------------------------------
# 函数：编译主工程
# ------------------------------------------------------------------------------
compile_mccl() {
    echo ">>> Starting compilation for MCCL..."
    echo "    Working Directory: $MCCL_DIR"
    
    cd "$MCCL_DIR" || exit 1

    local DEVICE_ARCHS
    DEVICE_ARCHS="$(device_archs_from_args)" || exit 1

    # 执行 clean 和 build
    # 注意：如果 make 失败，set -e (如果在脚本开头启用) 或下面的判断会捕获错误
    make clean
    if [ $? -ne 0 ]; then
        echo "Error: 'make clean' failed."
        exit 1
    fi

    echo "    Device architectures: ${DEVICE_ARCHS}"
    echo "    Parallel jobs: ${MCCL_BUILD_JOBS}"
    make -j"${MCCL_BUILD_JOBS}" MCCL_DEVICE_ARCHS="${DEVICE_ARCHS}" $EXTRA_MAIN_PARAMS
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
    
    # 1. 依赖检查
    if ! check_lib_built; then
        exit 1
    fi

    if ! load_built_archs; then
        exit 1
    fi
    print_build_arch_usage "-b/--build_bench" "$BUILT_ARCH_LIST"
    echo "    Architecture: ${BUILT_DEVICE_ARCHS}"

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
    rm -f "$BENCH_ARCHS_FILE"
    rm -drf build
    mkdir build
    
    if ! make -j"${MCCL_BUILD_JOBS}" \
         MCCL_HOME="$BUILD_DIR" \
         GENCODE="$BUILT_GENCODE_FLAGS" \
         MARCH="$BUILT_PRIMARY_ARCH" \
         $EXTRA_MAKE_PARAMS; then
        echo "Error: Failed to compile MCCL Benchmark."
        exit 1
    fi
    write_device_arch_record "$BENCH_ARCHS_FILE" "$BUILT_DEVICE_ARCHS"

    echo ">>> Benchmark compilation completed."
    echo "    Output directory: $BENCH_BUILD_DIR"
}

# ------------------------------------------------------------------------------
# 函数：编译带 MPI 支持的基准测试 (Benchmark with MPI)
# ------------------------------------------------------------------------------
compile_mccl_bench_mpi() {
    echo ">>> Compiling MCCL Benchmark (With MPI)..."
    echo "    MPI Home: ${MPI_HOME_PATH:-'System Default'}"

    # 1. 依赖检查
    if ! check_lib_built; then
        exit 1
    fi

    if ! load_built_archs; then
        exit 1
    fi
    print_build_arch_usage "-m/--build_mpi" "$BUILT_ARCH_LIST"
    echo "    Architecture: ${BUILT_DEVICE_ARCHS}"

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
    rm -f "$BENCH_MPI_ARCHS_FILE"
    rm -drf build-mpi
    mkdir build-mpi

    if ! make -j"${MCCL_BUILD_JOBS}" \
         BUILDDIR="build-mpi" \
         MCCL_HOME="$BUILD_DIR" \
         MPI=1 \
         $MPI_ARGS \
         GENCODE="$BUILT_GENCODE_FLAGS" \
         MARCH="$BUILT_PRIMARY_ARCH" \
         $EXTRA_MAKE_PARAMS; then
        echo "Error: Failed to compile MCCL Benchmark with MPI."
        exit 1
    fi
    write_device_arch_record "$BENCH_MPI_ARCHS_FILE" "$BUILT_DEVICE_ARCHS"

    echo ">>> MPI Benchmark compilation completed."
    echo "    Output directory: $BENCH_MPI_BUILD_DIR"
}

# ------------------------------------------------------------------------------
# 函数：编译示例程序 (Examples)
# ------------------------------------------------------------------------------
compile_mccl_examples() {
    echo ">>> Compiling MCCL Examples..."
    echo "    MPI Home: ${MPI_HOME_PATH:-'System Default'}"

    # 1. 依赖检查
    if ! check_lib_built; then
        exit 1
    fi

    if ! load_built_archs; then
        exit 1
    fi
    print_build_arch_usage "-e/--build_examples" "$BUILT_ARCH_LIST"
    echo "    Architecture: ${BUILT_DEVICE_ARCHS}"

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
    rm -f "$EXAMPLES_ARCHS_FILE"
    make clean \
         MCCL_HOME="$BUILD_DIR" \
         MUSA_HOME="$MUSA_HOME_PATH" \
         MPI=1 \
         $MPI_ARGS

    echo "    Parallel jobs: ${MCCL_EXAMPLES_JOBS}"
    make -j"${MCCL_EXAMPLES_JOBS}" \
         MCCL_HOME="$BUILD_DIR" \
         MUSA_HOME="$MUSA_HOME_PATH" \
         MPI=1 \
         MCC_GENCODE="$BUILT_GENCODE_FLAGS" \
         MARCH="$BUILT_PRIMARY_ARCH" \
         $MPI_ARGS || {
        echo "Error: Failed to compile MCCL Examples."
        exit 1
    }
    write_device_arch_record "$EXAMPLES_ARCHS_FILE" "$BUILT_DEVICE_ARCHS"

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
    if ! load_built_archs; then
        exit 1
    fi
    local PACKAGE_ARCHS
    PACKAGE_ARCHS="$(package_archs_from_device_archs "$BUILT_DEVICE_ARCHS")"
    cmake -DMUSA_ARCHS="$PACKAGE_ARCHS" -DCMAKE_INSTALL_PREFIX="$BUILD_DIR" -S "$SCRIPT_DIR/version-query" -B "$VERSION_QUERY_BUILD_DIR"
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
    if ! check_lib_built; then
        exit 1
    fi

    if ! load_built_archs; then
        exit 1
    fi
    if ! check_packaged_product_archs; then
        exit 1
    fi
    print_build_arch_usage "-p/--package" "$BUILT_ARCH_LIST"
    echo "    Packaging architectures: ${BUILT_ARCH_LIST}"

    if [ "$VERSION_OVERRIDE_SET" = true ]; then
        echo "    Warning: -v/--version is deprecated for packaging; using makefiles/version.mk."
    fi

    # 2. 直接复用 pkg/txz 的打包逻辑；包内容规则在 pkg/txz/create_txz.sh.in 中维护。
    make -j"${MCCL_BUILD_JOBS}" -C "$MCCL_DIR/pkg/txz" build \
         BUILDDIR="$BUILD_DIR" \
         MCCL_DEVICE_ARCHS="$BUILT_DEVICE_ARCHS" \
         MCC_GENCODE="--cuda-gpu-arch=mp_${BUILT_PRIMARY_ARCH}" \
         MCCL_PACKAGE_ARCH="$(package_archs_from_device_archs "$BUILT_DEVICE_ARCHS")"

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
