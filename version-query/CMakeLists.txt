#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

cmake_minimum_required(VERSION 3.16)
execute_process(
  COMMAND bash "-c" "grep '^RELEASE_MCCL_MAJOR' ${CMAKE_CURRENT_LIST_DIR}/../makefiles/version.mk | cut -d '=' -f 2 | sed 's/^ *//g'"
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  OUTPUT_VARIABLE MCCL_MAJOR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND bash "-c" "grep '^RELEASE_MCCL_MINOR' ${CMAKE_CURRENT_LIST_DIR}/../makefiles/version.mk | cut -d '=' -f 2 | sed 's/^ *//g'"
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  OUTPUT_VARIABLE MCCL_MINOR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND bash "-c" "grep '^RELEASE_MCCL_PATCH' ${CMAKE_CURRENT_LIST_DIR}/../makefiles/version.mk | cut -d '=' -f 2 | sed 's/^ *//g'"
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  OUTPUT_VARIABLE MCCL_PATCH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(version_string "${MCCL_MAJOR}.${MCCL_MINOR}.${MCCL_PATCH}")
set(version_status develop)
project(mccl VERSION ${version_string})
include(${CMAKE_CURRENT_LIST_DIR}/module_version/generate_version_query.cmake)
add_version_query(${version_status})