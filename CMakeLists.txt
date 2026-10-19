cmake_minimum_required(VERSION 3.25) # ipp6 is using 3.28

## MUSA_TOOLKIT
if (NOT CUSTOM_MUSA_PATH)
  set(CUSTOM_MUSA_PATH "/usr/local/musa")
endif()
set(MUSA_PATH "${CUSTOM_MUSA_PATH}")
set(ENV{MUSA_PATH} "${CUSTOM_MUSA_PATH}")
set(MUSA_CMAKE_PATH "${MUSA_PATH}/cmake")
# Add MUSA cmake modules path
list(APPEND CMAKE_MODULE_PATH ${MUSA_CMAKE_PATH})

# Set compilers: Only set C++ compiler to mcc, let CMake find appropriate C compiler automatically
# Do not set C compiler explicitly to allow system default
if(NOT CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER ${MUSA_PATH}/bin/mcc CACHE STRING "C++ compiler" FORCE)
endif()
# Ensure MUSA compiler uses mcc (this is typically handled by MUSAToolkit)
if(NOT CMAKE_MUSA_COMPILER)
    set(CMAKE_MUSA_COMPILER ${MUSA_PATH}/bin/mcc CACHE STRING "MUSA compiler" FORCE)
endif()

set(MUSA_VERBOSE_BUILD ON)
set(MTCC_LLD "${MUSA_PATH}/bin/lld")
set(MUSA_LLVMGOLD "${MUSA_PATH}/lib/LLVMgold.so")
# The release library is a multi-architecture fat binary.  Keep this as a
# CMake list so callers can still override it for a single-architecture
# developer build (for example, -DMCCL_MUSA_ARCHS=mp_31).  Shell callers
# must quote multi-architecture values: -DMCCL_MUSA_ARCHS='mp_31;mp_32'.
set(MCCL_MUSA_ARCHS "mp_31;mp_32" CACHE STRING
    "MUSA architectures embedded in libmccl (semicolon-separated)")
set(MCCL_REQUESTED_ARCHS "${MCCL_MUSA_ARCHS}")

# Version information
# Read makefiles/version.mk file
file(READ ${CMAKE_SOURCE_DIR}/makefiles/version.mk VERSION_CONTENT)
string(REGEX REPLACE ".*MCCL_MAJOR[ ]*:=[ ]*([0-9]+).*" "\\1" MCCL_MAJOR "${VERSION_CONTENT}")
string(REGEX REPLACE ".*MCCL_MINOR[ ]*:=[ ]*([0-9]+).*" "\\1" MCCL_MINOR "${VERSION_CONTENT}")
string(REGEX REPLACE ".*MCCL_PATCH[ ]*:=[ ]*([0-9]+).*" "\\1" MCCL_PATCH "${VERSION_CONTENT}")
string(REGEX REPLACE ".*MCCL_SUFFIX[ ]*:=[ ]*([a-zA-Z0-9]*).*" "\\1" MCCL_SUFFIX "${VERSION_CONTENT}")
string(REGEX REPLACE ".*PKG_REVISION[ ]*:=[ ]*([0-9]+).*" "\\1" PKG_REVISION "${VERSION_CONTENT}")
math(EXPR MCCL_VERSION_CODE "(${MCCL_MAJOR} * 10000) + (${MCCL_MINOR} * 100) + ${MCCL_PATCH}")

# Make version information available to C++ source files
add_compile_definitions(
    MCCL_USE_CMAKE
    MCCL_MAJOR=${MCCL_MAJOR}
    MCCL_MINOR=${MCCL_MINOR}
    MCCL_PATCH=${MCCL_PATCH}
    MCCL_VERSION_CODE=${MCCL_VERSION_CODE}
)

set(ENV{MCCL_USE_CMAKE} "1")
set(CMAKE_VERBOSE_MAKEFILE ON)

project(MCCL VERSION ${MCCL_MAJOR}.${MCCL_MINOR}.${MCCL_PATCH}
        LANGUAGES CXX C)

# Make CMAKE_BUILD_TYPE to release by default if not set
if(NOT CMAKE_BUILD_TYPE OR DEBUG)
    set(CMAKE_BUILD_TYPE "Release")
endif()

option(VERBOSE "Enable verbose output" OFF)
option(KEEP "Keep intermediate files" OFF)
option(DEBUG "Enable debug build" ON)
option(ASAN "Enable Address Sanitizer" OFF)
option(UBSAN "Enable Undefined Behavior Sanitizer" OFF)
option(TRACE "Enable tracing" ON)
option(USDT "Enable USDT probes" ON)
option(WERROR "Treat warnings as errors" OFF)
option(PROFAPI "Enable profiling API" OFF)
option(MTTX "Enable MTTX" ON)
option(RDMA_CORE "Enable RDMA core" OFF)
option(NET_PROFILER "Enable network profiler" OFF)
option(MLX5DV "Enable MLX5DV" OFF)
option(MAX_EXT_NET_PLUGINS "Maximum external network plugins" 0)
option(MCCL_MUSA_HAS_GRAPH_EDGE_DATA
       "Enable complete MUSA graph edge-data APIs, including musaStreamUpdateCaptureDependencies_v2"
       OFF)

if(MCCL_MUSA_HAS_GRAPH_EDGE_DATA)
    add_compile_definitions(MCCL_MUSA_HAS_GRAPH_EDGE_DATA=1)
else()
    add_compile_definitions(MCCL_MUSA_HAS_GRAPH_EDGE_DATA=0)
endif()

find_package(MUSAToolkit REQUIRED)

if(MCCL_MUSA_HAS_GRAPH_EDGE_DATA)
    include(CheckCXXSourceCompiles)
    set(_MCCL_SAVED_REQUIRED_INCLUDES "${CMAKE_REQUIRED_INCLUDES}")
    set(_MCCL_SAVED_REQUIRED_LIBRARIES "${CMAKE_REQUIRED_LIBRARIES}")
    set(CMAKE_REQUIRED_INCLUDES "${MUSAToolkit_INCLUDE_DIRS}")
    set(CMAKE_REQUIRED_LIBRARIES musart ${MUSAToolkit_LIBRARIES})
    check_cxx_source_compiles("
        #include <musa_runtime.h>
        extern \"C\" musaError_t MUSARTAPI musaStreamGetCaptureInfo_v3(
          musaStream_t, musaStreamCaptureStatus*, unsigned long long*, musaGraph_t*,
          const musaGraphNode_t**, const musaGraphEdgeData**, size_t*);
        extern \"C\" musaError_t MUSARTAPI musaStreamUpdateCaptureDependencies_v2(
          musaStream_t, musaGraphNode_t*, const musaGraphEdgeData*, size_t, unsigned int);
        extern \"C\" musaError_t MUSARTAPI musaGraphAddDependencies_v2(
          musaGraph_t, const musaGraphNode_t*, const musaGraphNode_t*,
          const musaGraphEdgeData*, size_t);
        int main() {
          musaGraphEdgeData edge{};
          (void)edge;
          (void)musaStreamGetCaptureInfo_v3(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
          (void)musaStreamUpdateCaptureDependencies_v2(nullptr, nullptr, nullptr, 0, 0);
          (void)musaGraphAddDependencies_v2(nullptr, nullptr, nullptr, nullptr, 0);
          return 0;
        }
    " MCCL_MUSA_GRAPH_EDGE_DATA_APIS_LINK)
    set(CMAKE_REQUIRED_INCLUDES "${_MCCL_SAVED_REQUIRED_INCLUDES}")
    set(CMAKE_REQUIRED_LIBRARIES "${_MCCL_SAVED_REQUIRED_LIBRARIES}")
    if(NOT MCCL_MUSA_GRAPH_EDGE_DATA_APIS_LINK)
        message(FATAL_ERROR
            "MCCL_MUSA_HAS_GRAPH_EDGE_DATA=1 requires MUSA Runtime APIs "
            "musaStreamGetCaptureInfo_v3, musaGraphAddDependencies_v2, "
            "musaStreamUpdateCaptureDependencies_v2, and musaGraphEdgeData.")
    endif()
endif()

# MUSA version detection with multi-level fallback mechanism
set(MUSA_MAJOR "")
set(MUSA_MINOR "")

# Level 1: Try to get version from MUSAToolkit_VERSION
if(MUSAToolkit_VERSION)
    string(REGEX MATCH "([0-9]+\\.[0-9]+)" MUSA_VERSION_MATCH "${MUSAToolkit_VERSION}")
    if(MUSA_VERSION_MATCH)
        string(REGEX MATCH "([0-9]+)" MUSA_MAJOR "${MUSA_VERSION_MATCH}")
        string(REGEX REPLACE ".*\\.([0-9]+)$" "\\1" MUSA_MINOR "${MUSA_VERSION_MATCH}")
    endif()
endif()

# Level 2: If still not found, try mcc --version
if(NOT MUSA_MAJOR OR NOT MUSA_MINOR)
    execute_process(
        COMMAND ${MUSA_PATH}/bin/mcc --version
        OUTPUT_VARIABLE MCC_VERSION_OUTPUT
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(MCC_VERSION_OUTPUT)
        # Extract version from mcc output (format may vary)
        string(REGEX MATCH "([0-9]+)\\.([0-9]+)" MCC_VERSION_MATCH "${MCC_VERSION_OUTPUT}")
        if(CMAKE_MATCH_1 AND CMAKE_MATCH_2)
            set(MUSA_MAJOR "${CMAKE_MATCH_1}")
            set(MUSA_MINOR "${CMAKE_MATCH_2}")
        endif()
    endif()
endif()

# Level 3: Final fallback to default version
if(NOT MUSA_MAJOR MATCHES "^[0-9]+$")
    set(MUSA_MAJOR "4") # Default to latest known version
endif()
if(NOT MUSA_MINOR MATCHES "^[0-9]+$")
    set(MUSA_MINOR "3") # Default to 3
endif()

# Print full MUSAToolkit_VERSION information
message(STATUS "Full MUSAToolkit_VERSION: ${MUSAToolkit_VERSION}")
message(STATUS "MUSA_VERSION: ${MUSA_MAJOR}.${MUSA_MINOR}")
message(STATUS "MUSA_MAJOR: ${MUSA_MAJOR}")
message(STATUS "MUSA_MINOR: ${MUSA_MINOR}")

# Add MUSA version definitions after find_package
add_compile_definitions(
    MUSA_MAJOR=${MUSA_MAJOR}
    MUSA_MINOR=${MUSA_MINOR}
)

# MUSA architecture flags
if(NOT DEFINED CMAKE_MUSA_ARCHITECTURES OR CMAKE_MUSA_ARCHITECTURES STREQUAL "")
    message(STATUS "CMAKE_MUSA_ARCHITECTURES not defined or empty, setting default values based on MUSA version")
    message(STATUS "MUSA version: ${MUSA_MAJOR}.${MUSA_MINOR}")

    if(MUSA_MAJOR EQUAL 4)
        set(CMAKE_MUSA_ARCHITECTURES "${MCCL_REQUESTED_ARCHS}")
    else()
        # For future MUSA versions, include all architectures up to the latest known
        set(CMAKE_MUSA_ARCHITECTURES "${MCCL_REQUESTED_ARCHS}")
    endif()
endif()
message(STATUS "Using MUSA_ARCHITECTURES: ${CMAKE_MUSA_ARCHITECTURES}")

# Canonicalize the effective architecture set before any target or list(GET)
# consumes it.  This mirrors the top-level Makefile's strip/sort behavior and
# turns duplicate or malformed inputs into an early, actionable error.
set(MCCL_SUPPORTED_MUSA_ARCHS mp_31 mp_32)
set(MCCL_EFFECTIVE_ARCHS)
foreach(_arch IN LISTS CMAKE_MUSA_ARCHITECTURES)
    string(STRIP "${_arch}" _arch)
    if(_arch STREQUAL "")
        continue()
    endif()
    list(APPEND MCCL_EFFECTIVE_ARCHS "${_arch}")
endforeach()
list(REMOVE_DUPLICATES MCCL_EFFECTIVE_ARCHS)
list(SORT MCCL_EFFECTIVE_ARCHS)

if(NOT MCCL_EFFECTIVE_ARCHS)
    message(FATAL_ERROR
        "MCCL architecture list is empty. Set -DMCCL_MUSA_ARCHS='mp_31;mp_32' "
        "or -DCMAKE_MUSA_ARCHITECTURES=mp_31;mp_32.")
endif()

foreach(_arch IN LISTS MCCL_EFFECTIVE_ARCHS)
    if(NOT _arch IN_LIST MCCL_SUPPORTED_MUSA_ARCHS)
        message(FATAL_ERROR
            "Unsupported MCCL architecture '${_arch}'. "
            "Supported architectures: ${MCCL_SUPPORTED_MUSA_ARCHS}")
    endif()
endforeach()

set(CMAKE_MUSA_ARCHITECTURES "${MCCL_EFFECTIVE_ARCHS}")
set(MUSA_ARCHS "${MCCL_EFFECTIVE_ARCHS}")
string(REPLACE ";" "_" MCCL_ARCH_KEY "${MUSA_ARCHS}")
string(REPLACE ";" " " MCCL_BUILD_ARCHS_RECORD "${MUSA_ARCHS}")
set(MCCL_BUILD_ARCHS_FILE "${CMAKE_BINARY_DIR}/obj/device/build_archs")
file(WRITE "${CMAKE_BINARY_DIR}/write_build_archs.cmake"
  "file(MAKE_DIRECTORY \"${CMAKE_BINARY_DIR}/obj/device\")\n"
  "file(WRITE \"${MCCL_BUILD_ARCHS_FILE}\" \"${MCCL_BUILD_ARCHS_RECORD}\")\n")
list(GET MUSA_ARCHS 0 MUSA_PRIMARY_ARCH)
message(STATUS "Effective MUSA architectures: ${MUSA_ARCHS} (primary: ${MUSA_PRIMARY_ARCH})")
message(STATUS "MCCL architecture cache key: ${MCCL_ARCH_KEY}")

# Dynamically derive MARCH and MARCH_TYPE from CMAKE_MUSA_ARCHITECTURES
# Match Makefile behavior: use first architecture and convert to numeric format
# Convert architecture code to MARCH value (e.g., "mp_31" -> 31).
if(MUSA_PRIMARY_ARCH MATCHES "mp_([0-9]+)")
    set(MARCH "${CMAKE_MATCH_1}")
else()
    set(MARCH "${MUSA_PRIMARY_ARCH}")
endif()
math(EXPR MARCH_TYPE "${MARCH} * 10")
message(STATUS "Derived MARCH=${MARCH}, MARCH_TYPE=${MARCH_TYPE} from architecture ${MUSA_PRIMARY_ARCH}")

add_definitions(-DMARCH_TYPE=${MARCH_TYPE})

# Define CXXBINFLAGS equivalent (basic binary compilation flags)
set(CXXBINFLAGS_BASE "-x musa -fPIC -fvisibility=hidden -Wnull-character -Wno-undefined-inline -Wall -Wno-unused-function -Wno-sign-compare -std=c++17 -Wvla")

# Define CXXFLAGS equivalent (complete compilation flags with all definitions)
set(CXXFLAGS_BASE "${CXXBINFLAGS_BASE} -mtgpu -DMUSA_MAJOR=${MUSA_MAJOR} -DMUSA_MINOR=${MUSA_MINOR} -DMARCH_TYPE=${MARCH_TYPE} -DMARCH=${MARCH}")

# Add include directories to CXXFLAGS
set(CXXFLAGS_BASE "${CXXFLAGS_BASE} -I${MUSAToolkit_INCLUDE_DIRS} -I${MUSAToolkit_INCLUDE_DIRS}/cccl")

# Set base CXX flags
set(CMAKE_CXX_FLAGS "${CXXFLAGS_BASE}")
set(MUSA_MCC_FLAGS "${MUSA_MCC_FLAGS} -x musa -Xmtxas -maxrregcount=96 -Xfatbin -fPIC -DMARCH_TYPE=${MARCH_TYPE} -DMARCH=${MARCH}")
set(KERNEL_DEVICE_FLAGS
    -x musa
    -mtgpu
    -pthread
    -fvisibility=hidden
    -std=c++17
    -fgpu-rdc
    -fPIC
    --musa-device-only
    -resource-usage
    "SHELL:-mllvm -mtgpu-assume-nested-constant-as-global"
    "SHELL:-mllvm -misched-topdown"
    "SHELL:-mllvm -mtgpu-complex-promote-alloca-opt=1"
    -ffast-math
)
set(KERNEL_HOST_FLAGS
    -x musa
    -std=c++17
    -fgpu-rdc
    -fPIC
    --musa-host-only
)

set(KERNEL_FATBIN_FLAGS
    -x musa
    -mtgpu
    -c
    -fgpu-rdc
    --musa-host-only
    -fPIC
    -pthread
    -mtgpu-fatbin-linkonce
)

# Debug/Release specific flags - match Makefile behavior exactly
if(CMAKE_BUILD_TYPE STREQUAL "Debug" OR DEBUG)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -g -ggdb3")
    set(CXXBINFLAGS_BASE "${CXXBINFLAGS_BASE} -O2 -g -ggdb3")
    set(MUSA_MCC_FLAGS "${MUSA_MCC_FLAGS} -mtgpu -fPIC -pthread -O2 -G -g")
    list(APPEND KERNEL_DEVICE_FLAGS -O2 -g -ggdb3)
    list(APPEND KERNEL_HOST_FLAGS   -O2 -g -ggdb3)
    message(STATUS "Enable Debug")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -g")
    set(CXXBINFLAGS_BASE "${CXXBINFLAGS_BASE} -O3 -g")
    set(MUSA_MCC_FLAGS "${MUSA_MCC_FLAGS} -mtgpu -fPIC -pthread -O3")
    list(APPEND KERNEL_DEVICE_FLAGS -O3 -g)
    list(APPEND KERNEL_HOST_FLAGS   -O3 -g)
endif()

# Sanitizer options
if(ASAN)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -static-libasan")
endif()

if(UBSAN)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=undefined")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=undefined -static-libubsan")
endif()

# Additional options
if(TRACE)
    add_definitions(-DENABLE_TRACE)
endif()

if(USDT)
    add_definitions(-DENABLE_USDT)
endif()

if(NOT MTTX)
    add_definitions(-DMTTX_DISABLE)
endif()

if(WERROR)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
endif()

if(PROFAPI)
    add_definitions(-DPROFAPI)
endif()

set(EXTRA_LIBS)

# RDMA and MLX5DV are Linux-specific features
if(RDMA_CORE)
    add_definitions(-DMCCL_BUILD_RDMA_CORE=1)
    find_library(VERBS_LIBRARY NAMES verbs)
    if(VERBS_LIBRARY)
        list(APPEND EXTRA_LIBS ${VERBS_LIBRARY})
    endif()
endif()

if(MLX5DV)
    add_definitions(-DMCCL_BUILD_MLX5DV=1)
    find_library(MLX5_LIBRARY NAMES mlx5)
    if(MLX5_LIBRARY)
        list(APPEND EXTRA_LIBS ${MLX5_LIBRARY})
    endif()
endif()

if(NET_PROFILER)
    add_definitions(-DMCCL_ENABLE_NET_PROFILING=1)
endif()

if(MAX_EXT_NET_PLUGINS GREATER 0)
    add_definitions(-DMCCL_NET_MAX_PLUGINS=${MAX_EXT_NET_PLUGINS})
endif()

# add_definitions(-DDOCA_VERBS_USE_MUSA_WRAPPER)
add_definitions(-DDOCA_VERBS_USE_NET_WRAPPER)
add_definitions(-DMCCL_GIN_PROXY_ENABLE=1)

# Library dependencies
find_library(RT_LIBRARY NAMES rt)
if(RT_LIBRARY)
    list(APPEND EXTRA_LIBS ${RT_LIBRARY})
endif()

add_subdirectory(ext-net)
add_subdirectory(ext-profiler/example)
add_subdirectory(ext-tuner/example)
add_subdirectory(src)
