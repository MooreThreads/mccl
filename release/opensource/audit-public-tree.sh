#!/usr/bin/env bash
# Audit the generated MCCL public tree: exclusions, internal references,
# license headers, archive export boundary and archive completeness.
# Exit non-zero on failure.
set -uo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
RULES_DIR="release/opensource"
ALLOWLIST="$RULES_DIR/audit-allowlist.txt"
fail=0

mapfile -t excluded_paths < <(grep -vE '^[[:space:]]*(#|$)' "$RULES_DIR/exclude-paths.txt" || true)

echo "[audit] 1/5 excluded paths absent from the tree"
local_fail=0
for p in "${excluded_paths[@]}"; do
  hits="$(git ls-files -- "$p")"
  if [ -n "$hits" ]; then
    echo "FAIL: excluded path tracked: $p"
    local_fail=1
  fi
done
if [ "$local_fail" -eq 0 ]; then echo "PASS: no excluded paths tracked"; else fail=1; fi

echo "[audit] 2/5 internal reference scan"
pattern='sh-code\.mthreads|confluence\.mthreads|jira\.mthreads|mccxadmin|/data/|moore threads|Moore Threads/|10\.[0-9]+\.[0-9]+\.[0-9]+'
leaks="$(git grep -n -I -E "$pattern" -- . ':!release/' ':!.gitattributes' ':!.gitmodules' 2>/dev/null || true)"
if [ -n "$leaks" ] && [ -f "$ALLOWLIST" ]; then
  leaks="$(printf '%s\n' "$leaks" | grep -vE -f <(grep -vE '^[[:space:]]*(#|$)' "$ALLOWLIST") || true)"
fi
if [ -n "$leaks" ]; then
  echo "FAIL: internal references found:"
  printf '%s\n' "$leaks"
  fail=1
else
  echo "PASS: no unaccepted internal references"
fi

echo "[audit] 3/5 license header coverage"
missing=0
while IFS= read -r f; do
  if ! head -25 "$f" | grep -qE 'SPDX-License-Identifier|Copyright'; then
    echo "MISSING LICENSE HEADER: $f"
    missing=1
  fi
done < <(git ls-files 'src/**' 'examples/**' 'bindings/**' 'contrib/**' \
           ext-net ext-profiler ext-tuner | grep -E '\.(cc|h|hpp|cu|cuh|py|pyx|pxd|sh)$')
if [ "$missing" -eq 0 ]; then echo "PASS: license headers present"; else fail=1; fi

echo "[audit] 4/5 archive export boundary"
boundary="$(git archive --format=tar HEAD 2>/dev/null | tar -tf - | grep -E '^(release/|\.gitmodules$)' || true)"
if [ -n "$boundary" ]; then
  echo "FAIL: export contains internal paths:"
  printf '%s\n' "$boundary"
  fail=1
else
  echo "PASS: archive export boundary clean"
fi

echo "[audit] 5/5 archive completeness (every public file exported)"
tracked="$(git ls-files | grep -vE '^release/|^\.gitmodules$|^tools/mccl-test$' | sort)"
archived="$(git archive --format=tar HEAD 2>/dev/null | tar -tf - | grep -v '/$' | sort)"
missing_files="$(comm -23 <(printf '%s\n' "$tracked") <(printf '%s\n' "$archived") || true)"
extra_files="$(comm -13 <(printf '%s\n' "$tracked") <(printf '%s\n' "$archived") || true)"
if [ -n "$missing_files" ] || [ -n "$extra_files" ]; then
  echo "FAIL: archive does not match the public file set"
  [ -n "$missing_files" ] && { echo "missing from archive:"; printf '%s\n' "$missing_files"; }
  [ -n "$extra_files" ] && { echo "unexpected in archive:"; printf '%s\n' "$extra_files"; }
  fail=1
else
  echo "PASS: archive contains exactly the public file set"
fi

if [ "$fail" -eq 0 ]; then
  echo "[audit] PASS"
else
  echo "[audit] FAIL"
fi
exit "$fail"
