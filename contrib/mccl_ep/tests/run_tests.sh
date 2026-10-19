#!/usr/bin/env bash
#
# Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MCCL_HOME="${MCCL_HOME:-$(cd "${SCRIPT_DIR}/../../../build" && pwd)}"
MCCL_EP_BUILDDIR="${MCCL_EP_BUILDDIR:-${MCCL_HOME}}"
NUM_GPUS="${1:-4}"

export LD_LIBRARY_PATH="${MCCL_EP_BUILDDIR}/lib:${MCCL_HOME}/lib:${LD_LIBRARY_PATH:-}"

OVERALL_FAIL=0

run_suite() {
    local BINARY="$1"
    local SUITE_NAME="$2"
    local MIN_GPUS="${3:-4}"
    local TEST_BIN="${MCCL_EP_BUILDDIR}/test/mccl_ep/${BINARY}"

    if [[ ! -x "${TEST_BIN}" ]]; then
        echo "ERROR: binary not found: ${TEST_BIN}"
        echo "Build first:  make -C ${SCRIPT_DIR} MCCL_HOME=${MCCL_HOME} MCCL_EP_BUILDDIR=${MCCL_EP_BUILDDIR}"
        return 1
    fi

    if (( NUM_GPUS < MIN_GPUS )); then
        echo "${SUITE_NAME}: requires at least ${MIN_GPUS} GPUs, found ${NUM_GPUS}. Skipping."
        return 0
    fi

    local LOG_FILE
    LOG_FILE="$(mktemp)"
    local FAIL=0

    echo "=== ${SUITE_NAME} ==="
    echo "  GPUs: ${NUM_GPUS}   Binary: ${TEST_BIN}"
    echo

    mpirun --allow-run-as-root -np "${NUM_GPUS}" "${TEST_BIN}" > "${LOG_FILE}" 2>&1 || FAIL=1
    cat "${LOG_FILE}"

    if (( FAIL )); then
        echo "=== ${SUITE_NAME}: FAILED ==="
        OVERALL_FAIL=1
    else
        echo "=== ${SUITE_NAME}: ALL PASSED ==="
    fi

    rm -f "${LOG_FILE}"
}

run_suite "test_output_layout" "EP Output Layout Tests"
run_suite "test_handle_maps"   "EP Handle Maps Tests"
run_suite "test_lifecycle"     "EP Lifecycle Tests"
run_suite "test_ht_bwd"        "EP HT Backward Tests"
run_suite "test_tensor_create" "EP Tensor Create Tests"
run_suite "test_ht_stale_routing_map" "EP HT Stale Routing Map Tests"

exit "${OVERALL_FAIL}"
