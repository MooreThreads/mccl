#!/usr/bin/env bash
# Export the MCCL public tree: git archive (honours export-ignore) plus
# materialized tools/mccl-test submodule content, then generate SHA256SUMS.
# Usage: release/opensource/export-public-tree.sh [OUTPUT_DIR]
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${1:-$ROOT/build/opensource-export/$STAMP}"
mkdir -p "$OUT"

git archive --format=tar HEAD | tar -x -C "$OUT"

if [ -d tools/mccl-test ] && [ -n "$(ls -A tools/mccl-test 2>/dev/null)" ]; then
  mkdir -p "$OUT/tools/mccl-test"
  git -C tools/mccl-test archive --format=tar HEAD | tar -x -C "$OUT/tools/mccl-test"
  # The submodule README carries an outdated repository URL. The submodule is an
  # external repository, so the public export corrects the link here.
  if [ -f "$OUT/tools/mccl-test/README.md" ]; then
    sed -i 's|http://github.com/mthreads/mccl|https://github.com/MooreThreads/mccl|g'       "$OUT/tools/mccl-test/README.md"
  fi
else
  echo "[export] WARN: tools/mccl-test not initialized; run: git submodule update --init tools/mccl-test"
fi

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS )

echo "[export] out=$OUT files=$(find "$OUT" -type f | wc -l) sums=$(wc -l < "$OUT/SHA256SUMS")"
