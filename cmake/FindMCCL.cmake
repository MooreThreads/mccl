#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set(MCCL_INCLUDE_DIR $ENV{MCCL_INCLUDE_DIR} CACHE PATH "Folder contains MTHREADS MCCL headers")
set(MCCL_LIB_DIR $ENV{MCCL_LIB_DIR} CACHE PATH "Folder contains MTHREADS MCCL libraries")
set(MCCL_VERSION $ENV{MCCL_VERSION} CACHE STRING "Version of MCCL to build with")

if ($ENV{MCCL_ROOT_DIR})
  message(WARNING "MCCL_ROOT_DIR is deprecated. Please set MCCL_ROOT instead.")
endif()
list(APPEND MCCL_ROOT $ENV{MCCL_ROOT_DIR} ${MUSA_TOOLKIT_ROOT_DIR})
# Compatible layer for CMake <3.12. MCCL_ROOT will be accounted in for searching paths and libraries for CMake >=3.12.
list(APPEND CMAKE_PREFIX_PATH ${MCCL_ROOT})

find_path(MCCL_INCLUDE_DIRS
  NAMES mccl.h
  HINTS ${MCCL_INCLUDE_DIR})

if (USE_STATIC_MCCL)
  MESSAGE(STATUS "USE_STATIC_MCCL is set. Linking with static MCCL library.")
  SET(MCCL_LIBNAME "mccl_static")
  if (MCCL_VERSION)  # Prefer the versioned library if a specific MCCL version is specified
    set(CMAKE_FIND_LIBRARY_SUFFIXES ".a.${MCCL_VERSION}" ${CMAKE_FIND_LIBRARY_SUFFIXES})
  endif()
else()
  SET(MCCL_LIBNAME "mccl")
  if (MCCL_VERSION)  # Prefer the versioned library if a specific MCCL version is specified
    set(CMAKE_FIND_LIBRARY_SUFFIXES ".so.${MCCL_VERSION}" ${CMAKE_FIND_LIBRARY_SUFFIXES})
  endif()
endif()

find_library(MCCL_LIBRARIES
  NAMES ${MCCL_LIBNAME}
  HINTS ${MCCL_LIB_DIR})

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(MCCL DEFAULT_MSG MCCL_INCLUDE_DIRS MCCL_LIBRARIES)

if(MCCL_FOUND)  # obtaining MCCL version and some sanity checks
  set (MCCL_HEADER_FILE "${MCCL_INCLUDE_DIRS}/mccl.h")
  message (STATUS "Determining MCCL version from ${MCCL_HEADER_FILE}...")
  set (OLD_CMAKE_REQUIRED_INCLUDES ${CMAKE_REQUIRED_INCLUDES})
  list (APPEND CMAKE_REQUIRED_INCLUDES ${MCCL_INCLUDE_DIRS})
  include(CheckCXXSymbolExists)
  check_cxx_symbol_exists(MCCL_VERSION_CODE mccl.h MCCL_VERSION_DEFINED)

  if (MCCL_VERSION_DEFINED)
    set(file "${PROJECT_BINARY_DIR}/detect_mccl_version.cc")
    file(WRITE ${file} "
      #include <iostream>
      #include <mccl.h>
      int main()
      {
        std::cout << MCCL_MAJOR << '.' << MCCL_MINOR << '.' << MCCL_PATCH << std::endl;

        int x;
        mcclGetVersion(&x);
        return x == MCCL_VERSION_CODE;
      }
")
    try_run(MCCL_VERSION_MATCHED compile_result ${PROJECT_BINARY_DIR} ${file}
          RUN_OUTPUT_VARIABLE MCCL_VERSION_FROM_HEADER
          CMAKE_FLAGS  "-DINCLUDE_DIRECTORIES=${MCCL_INCLUDE_DIRS}"
          LINK_LIBRARIES ${MCCL_LIBRARIES})
    if (NOT MCCL_VERSION_MATCHED)
      message(FATAL_ERROR "Found MCCL header version and library version do not match! \
(include: ${MCCL_INCLUDE_DIRS}, library: ${MCCL_LIBRARIES}) Please set MCCL_INCLUDE_DIR and MCCL_LIB_DIR manually.")
    endif()
    message(STATUS "MCCL version: ${MCCL_VERSION_FROM_HEADER}")
  else()
    message(STATUS "MCCL version < 2.3.5-5")
  endif ()
  set (CMAKE_REQUIRED_INCLUDES ${OLD_CMAKE_REQUIRED_INCLUDES})

  message(STATUS "Found MCCL (include: ${MCCL_INCLUDE_DIRS}, library: ${MCCL_LIBRARIES})")
  mark_as_advanced(MCCL_ROOT_DIR MCCL_INCLUDE_DIRS MCCL_LIBRARIES)
endif()