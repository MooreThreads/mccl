# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# MCCL EP Example/Library CMake Configuration

cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(MCCL_EP_MUSA_ROOT "$ENV{MUSA_HOME}" CACHE PATH
      "MUSA toolkit root used to build MCCL EP")
  if(NOT MCCL_EP_MUSA_ROOT)
    set(MCCL_EP_MUSA_ROOT "/usr/local/musa" CACHE PATH
        "MUSA toolkit root used to build MCCL EP" FORCE)
  endif()
  list(APPEND CMAKE_MODULE_PATH
      "${MCCL_EP_MUSA_ROOT}/cmake"
      "${MCCL_EP_MUSA_ROOT}/cmake/Modules")
  set(ENV{MUSA_PATH} "${MCCL_EP_MUSA_ROOT}")
  set(CMAKE_CXX_COMPILER "${MCCL_EP_MUSA_ROOT}/bin/mcc" CACHE FILEPATH "" FORCE)
  set(CMAKE_MUSA_COMPILER "${MCCL_EP_MUSA_ROOT}/bin/mcc" CACHE FILEPATH "" FORCE)
  set(CMAKE_CXX_FLAGS_INIT "--musa-path=${MCCL_EP_MUSA_ROOT}")
  set(CMAKE_MUSA_FLAGS_INIT "--musa-path=${MCCL_EP_MUSA_ROOT}")
  project(MCCLEP VERSION 0.1.0 LANGUAGES CXX MUSA)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(MCCL_EP_VERSION "0.1.0" CACHE STRING "MCCL EP package version")
set(MCCL_EP_GPU_ARCH "mp_31" CACHE STRING "MUSA GPU architecture for MCCL EP")
set(_MCCL_EP_LSA_TEAM_SIZE_MIN "4" CACHE STRING
    "Minimum LSA team size to instantiate")
set(_MCCL_EP_LSA_TEAM_SIZE_MAX "32" CACHE STRING
    "Maximum LSA team size to instantiate")
set(_MCCL_EP_NUM_LSA_TEAMS_LIST "1;2;3;4;8" CACHE STRING
    "NUM_LSA_TEAMS values to instantiate")

set(MCCL_ROOT "" CACHE PATH "MCCL package root containing matching include/ and lib/")
set(MCCL_INSTALL_PREFIX "/usr/local/musa" CACHE PATH "Preferred install.sh MCCL prefix")
get_filename_component(_MCCL_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(MCCL_PACKAGE_ROOT "${_MCCL_REPO_ROOT}/package/mccl" CACHE PATH "Extracted MCCL package fallback")
set(MCCL_SOURCE_BUILD_ROOT "${_MCCL_REPO_ROOT}/build" CACHE PATH "MCCL source-build fallback")

# Select one complete MCCL root.  Do not let find_path/find_library combine
# headers from one release with libmccl.so from another release.
if(MCCL_ROOT)
  set(_mccl_candidates "${MCCL_ROOT}")
elseif(DEFINED ENV{MCCL_ROOT} AND NOT "$ENV{MCCL_ROOT}" STREQUAL "")
  set(_mccl_candidates "$ENV{MCCL_ROOT}")
else()
  set(_mccl_candidates
      "${MCCL_INSTALL_PREFIX}"
      "${MCCL_PACKAGE_ROOT}"
      "${MCCL_SOURCE_BUILD_ROOT}")
endif()

unset(_selected_mccl_root)
foreach(_candidate IN LISTS _mccl_candidates)
  if(EXISTS "${_candidate}/include/mccl.h"
     AND EXISTS "${_candidate}/include/mccl_device.h"
     AND EXISTS "${_candidate}/include/mccl_device/core.h"
     AND EXISTS "${_candidate}/lib/libmccl.so")
    get_filename_component(_selected_mccl_root "${_candidate}" ABSOLUTE)
    break()
  endif()
endforeach()

if(NOT _selected_mccl_root)
  string(JOIN "\n  " _searched_roots ${_mccl_candidates})
  message(FATAL_ERROR
    "Could not find one complete MCCL package root. Searched:\n  ${_searched_roots}\n"
    "Set -DMCCL_ROOT=<prefix> where <prefix>/include and <prefix>/lib match.")
endif()

set(MCCL_ROOT "${_selected_mccl_root}" CACHE PATH "Selected MCCL package root" FORCE)
set(MCCL_INCLUDE_DIR "${MCCL_ROOT}/include")
set(MCCL_LIBRARY "${MCCL_ROOT}/lib/libmccl.so")
message(STATUS "MCCL EP using MCCL_ROOT=${MCCL_ROOT}")

if(NOT TARGET MCCL::MCCL)
  add_library(MCCL::MCCL UNKNOWN IMPORTED)
  set_target_properties(MCCL::MCCL PROPERTIES
    IMPORTED_LOCATION "${MCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${MCCL_INCLUDE_DIR}")
endif()

set(MCCL_EP_SOURCES
    mccl_ep.cc
    device/low_latency.cu
    device/hybridep_adapter.cu)
# MUSA's CMake module does not claim the CUDA-style .cu suffix automatically.
# Mark every translation unit explicitly so device kernels are not silently
# omitted from the generated build graph.
set_source_files_properties(${MCCL_EP_SOURCES} PROPERTIES LANGUAGE MUSA)

function(mccl_ep_configure_target target)
  target_compile_features(${target} PUBLIC cxx_std_17)
  # The MUSA CMake module does not currently add these frontend switches for
  # all translation-unit suffixes, so keep them explicit and consistent with
  # the validated Makefile build.
  target_compile_options(${target} PRIVATE
      -x musa -mtgpu -std=c++17
      "--cuda-gpu-arch=${MCCL_EP_GPU_ARCH}")
  target_link_options(${target} PRIVATE -mtgpu)
  target_compile_definitions(${target} PRIVATE
      _MCCL_EP_LSA_TEAM_SIZE_MIN=${_MCCL_EP_LSA_TEAM_SIZE_MIN}
      _MCCL_EP_LSA_TEAM_SIZE_MAX=${_MCCL_EP_LSA_TEAM_SIZE_MAX})
  foreach(_team_count IN LISTS _MCCL_EP_NUM_LSA_TEAMS_LIST)
    target_compile_definitions(${target} PRIVATE
        _MCCL_EP_NUM_LSA_TEAMS_${_team_count}=1)
  endforeach()
  target_include_directories(${target}
      PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/device
        ${MCCL_INCLUDE_DIR})
  # mccl_ep.h includes mccl.h, so the MCCL include dependency is public.
  target_link_libraries(${target} PUBLIC MCCL::MCCL PRIVATE musart atomic)
  set_target_properties(${target} PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      MUSA_SEPARABLE_COMPILATION ON
      NO_SYSTEM_FROM_IMPORTED ON)
  if(CMAKE_MUSA_ARCHITECTURES)
    set_target_properties(${target} PROPERTIES
        MUSA_ARCHITECTURES "${CMAKE_MUSA_ARCHITECTURES}")
  endif()
endfunction()

add_library(mccl_ep_shared SHARED ${MCCL_EP_SOURCES})
set_target_properties(mccl_ep_shared PROPERTIES
    OUTPUT_NAME mccl_ep
    VERSION ${MCCL_EP_VERSION}
    SOVERSION 0)
mccl_ep_configure_target(mccl_ep_shared)

add_library(mccl_ep_static STATIC ${MCCL_EP_SOURCES})
set_target_properties(mccl_ep_static PROPERTIES OUTPUT_NAME mccl_ep_static)
mccl_ep_configure_target(mccl_ep_static)

install(TARGETS mccl_ep_shared mccl_ep_static
    EXPORT MCCLEPTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/mccl_ep.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

configure_package_config_file(
    cmake/MCCLEPConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/MCCLEPConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MCCLEP")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/MCCLEPConfigVersion.cmake"
    VERSION ${MCCL_EP_VERSION}
    COMPATIBILITY SameMajorVersion)

install(EXPORT MCCLEPTargets
    FILE MCCLEPTargets.cmake
    NAMESPACE MCCLEP::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MCCLEP")
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/MCCLEPConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/MCCLEPConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/MCCLEP")

configure_file(pkg/mccl-ep.pc.in
    "${CMAKE_CURRENT_BINARY_DIR}/mccl-ep.pc" @ONLY)
configure_file(pkg/manifest.in
    "${CMAKE_CURRENT_BINARY_DIR}/manifest.txt" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mccl-ep.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/manifest.txt"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/mccl-ep")
install(FILES README.md RELEASE.md
    DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/mccl-ep")
install(PROGRAMS pkg/install.sh DESTINATION .)

set(CPACK_PACKAGE_NAME "mccl-ep")
set(CPACK_PACKAGE_VERSION ${MCCL_EP_VERSION})
set(CPACK_GENERATOR "TXZ")
set(CPACK_PACKAGE_FILE_NAME
    "mccl-ep-${MCCL_EP_VERSION}-${CMAKE_SYSTEM_PROCESSOR}")
include(CPack)
