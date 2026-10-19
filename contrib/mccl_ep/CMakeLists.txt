# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# MCCL EP Example/Library CMake Configuration

if(DEFINED CMAKE_MUSA_ARCHITECTURES)
  foreach(arch IN LISTS CMAKE_MUSA_ARCHITECTURES)
    if(arch LESS 22)
      message(FATAL_ERROR "MCCL_EP requires mp_22 or higher. CMAKE_MUSA_ARCHITECTURES=${CMAKE_MUSA_ARCHITECTURES}")
    endif()
  endforeach()
endif()

# Source files
set(MCCL_EP_HOST_SRC
    mccl_ep.cc
)

set(MCCL_EP_DEVICE_SRC
    device/low_latency.cu
    device/hybridep_adapter.cu
)

set(MCCL_EP_SRC
    ${MCCL_EP_HOST_SRC}
    ${MCCL_EP_DEVICE_SRC}
)

add_library(mccl_ep_shared SHARED
    ${MCCL_EP_SRC}
)
add_library(mccl_ep_static STATIC
    ${MCCL_EP_SRC}
)
add_custom_target(mccl_ep_lib DEPENDS mccl_ep_shared mccl_ep_static)

set(MCCL_EP_TARGETS mccl_ep_shared mccl_ep_static)

set_target_properties(mccl_ep_shared mccl_ep_static PROPERTIES
    OUTPUT_NAME "mccl_ep"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    MUSA_SEPARABLE_COMPILATION ON
    MUSA_RESOLVE_DEVICE_SYMBOLS ON
    MUSA_ARCHITECTURES "90"
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    MUSA_STANDARD 17
    MUSA_STANDARD_REQUIRED ON
)

# Configurable LSA team size range for compile-time instantiation.
# Restricting the range reduces build time during development.  Example:
#   cmake ... -D_MCCL_EP_LSA_TEAM_SIZE_MIN=8 -D_MCCL_EP_LSA_TEAM_SIZE_MAX=8
set(_MCCL_EP_LSA_TEAM_SIZE_MIN "4" CACHE STRING
    "Minimum LSA team size to compile (must be multiple of 4, min 4)")
set(_MCCL_EP_LSA_TEAM_SIZE_MAX "32" CACHE STRING
    "Maximum LSA team size to compile (must be multiple of 4, max 32)")
set(_MCCL_EP_NUM_LSA_TEAMS_LIST "1;2;3;4;8" CACHE STRING
    "List of NUM_LSA_TEAMS values to compile (subset of 1 2 3 4 8)")

set(MCCL_EP_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/device
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_BINARY_DIR}/include/mccl_device
    ${CMAKE_SOURCE_DIR}/src/include
    ${MUSAToolkit_INCLUDE_DIRS}
    ${MUSAToolkit_INCLUDE_DIRS}/cccl
)

# Allow device code to call host constexpr with --expt-relaxed-constexpr
# Hides all symbols by default in the host compiled object files with -fvisibility=hidden
foreach(t IN LISTS MCCL_EP_TARGETS)
    target_compile_options(${t} PRIVATE
        $<$<COMPILE_LANGUAGE:MUSA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:MUSA>:--compiler-options=-fvisibility=hidden>
    )
    target_compile_definitions(${t} PRIVATE
        _MCCL_EP_LSA_TEAM_SIZE_MIN=${_MCCL_EP_LSA_TEAM_SIZE_MIN}
        _MCCL_EP_LSA_TEAM_SIZE_MAX=${_MCCL_EP_LSA_TEAM_SIZE_MAX})
    target_include_directories(${t} PUBLIC ${MCCL_EP_INCLUDE_DIRS})
    target_link_libraries(${t} PUBLIC mccl ${MUSAToolkit_LIBRARIES})
endforeach()

foreach(N IN LISTS _MCCL_EP_NUM_LSA_TEAMS_LIST)
    foreach(t IN LISTS MCCL_EP_TARGETS)
        target_compile_definitions(${t} PRIVATE _MCCL_EP_NUM_LSA_TEAMS_${N}=1)
    endforeach()
endforeach()

# Copy headers to build/include (runs at configure)
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include")
configure_file(include/mccl_ep.h "${CMAKE_BINARY_DIR}/include/mccl_ep.h" COPYONLY)

# Install to custom prefix
install(FILES
    include/mccl_ep.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(TARGETS ${MCCL_EP_TARGETS}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
