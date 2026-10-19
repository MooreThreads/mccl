#!/usr/bin/env bash
# Copyright (c) 2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0


set -u

here=$(cd "$(dirname "$0")" && pwd)
mccl_log=${MCCL_LOG_FILE:-"$here/devcomm_resource_window_lifecycle.log"}
console_log="$here/devcomm_resource_window_lifecycle.console.log"

rm -f "$mccl_log" "$console_log"

MCCL_DEBUG=WARN MCCL_DEBUG_FILE="$mccl_log" \
  "$here/devcomm_resource_window_lifecycle" >"$console_log" 2>&1
status=$?

cat "$console_log"
if [[ -f "$mccl_log" ]]; then
  cat "$mccl_log"
fi

if grep -q "MemManager: cannot untrack .*entry not found" \
    "$console_log" "$mccl_log" 2>/dev/null; then
  echo "ERROR: DevComm resource-window teardown reported an unmatched untrack" >&2
  exit 1
fi

exit "$status"
