#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

function(setup_test_environment)
    # Uncomment the following lines when building for unittest
    # cmake_minimum_required(VERSION 3.25) # ipp6 is using 3.28
    # project(mccl_kernel LANGUAGES CXX)
    # set(CMAKE_CXX_COMPILER /usr/local/musa/bin/mcc)
    # message("CMAKE_CXX_COMPILER: ${CMAKE_CXX_COMPILER}")
    # set(MUSA_VERBOSE_BUILD ON)
    # set(MTCC_LLD /usr/local/musa/bin/lld)
    # set(MUSA_ARCHS mp_31)
    
    # Set environment variable for CMake usage
    set(ENV{MCCL_USE_CMAKE} 1)
endfunction()

# Function to create device and host object libraries with common properties
function(create_device_host_libraries TARGET_NAME)
    add_library(device_only${TARGET_NAME} OBJECT)
    add_library(host_only${TARGET_NAME} OBJECT)
    
    set_target_properties(device_only${TARGET_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set_target_properties(host_only${TARGET_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    
    # Auxiliary/example targets use one developer architecture. The MCCL
    # library device build creates one target per architecture in
    # src/device/CMakeLists.txt and adds its own --offload-arch flag.
    list(GET MUSA_ARCHS 0 DEFAULT_MUSA_ARCH)
    target_compile_options(device_only${TARGET_NAME} PRIVATE ${KERNEL_DEVICE_FLAGS} --offload-arch=${DEFAULT_MUSA_ARCH})
    target_compile_options(host_only${TARGET_NAME} PRIVATE ${KERNEL_HOST_FLAGS})
    
    message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
    message(STATUS "CMAKE_CXX_FLAGS_RELEASE: ${CMAKE_CXX_FLAGS_RELEASE}")
    message(STATUS "Target compile options: ${TARGET_COMPILE_OPTIONS}")
endfunction()
