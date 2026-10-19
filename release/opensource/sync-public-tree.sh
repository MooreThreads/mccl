#!/usr/bin/env bash
# Regenerate the MCCL public (opensource) tree from a develop ref.
# Usage: release/opensource/sync-public-tree.sh [SOURCE_REF]   (default origin/develop)
# Must run at the root of an opensource worktree. Does not commit.
set -euo pipefail

SOURCE_REF="${1:-origin/develop}"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
RULES_DIR="release/opensource"

branch="$(git rev-parse --abbrev-ref HEAD)"
case "$branch" in
  opensource_*|opensource/*) ;;
  *) echo "ERROR: branch '$branch' is not an opensource branch" >&2; exit 1 ;;
esac

source_commit="$(git rev-parse "${SOURCE_REF}^{commit}")"

mapfile -t public_paths < <(grep -vE '^[[:space:]]*(#|$)' "$RULES_DIR/public-paths.txt" || true)
mapfile -t excluded_paths < <(grep -vE '^[[:space:]]*(#|$)' "$RULES_DIR/exclude-paths.txt" || true)

echo "[sync] source: $SOURCE_REF @ $source_commit"
echo "[sync] removing tracked files outside $RULES_DIR ..."
git ls-files | grep -v '^release/' | xargs -r git rm -q -f --ignore-unmatch --

echo "[sync] checking out public paths ..."
git checkout "$SOURCE_REF" -- "${public_paths[@]}"

echo "[sync] removing excluded paths ..."
for p in "${excluded_paths[@]}"; do
  if git ls-files --error-unmatch -- "$p" >/dev/null 2>&1; then
    git rm -r -q -f --ignore-unmatch -- "$p"
  fi
  rm -rf -- "$p"
done

echo "[sync] installing .gitattributes template ..."
cp "$RULES_DIR/gitattributes.template" .gitattributes

if [ -s "$RULES_DIR/public-fixes.patch" ]; then
  echo "[sync] applying public-only fixes ..."
  git apply --whitespace=nowarn "$RULES_DIR/public-fixes.patch"
fi

if [ -f .gitmodules ]; then
  echo "[sync] initializing submodule content (needed for export) ..."
  git submodule update --init --recursive >/dev/null 2>&1 \
    || echo "[sync] WARN: submodule init failed; export-public-tree.sh will need it"
fi

python3 - "$RULES_DIR" "$SOURCE_REF" "$source_commit" <<'PY'
import datetime, json, sys

rules, ref, commit = sys.argv[1], sys.argv[2], sys.argv[3]
path = f"{rules}/SYNC-STATE.json"
with open(path, encoding="utf-8") as f:
    state = json.load(f)
state["source_ref"] = ref
state["source_commit"] = commit
state["synced_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
with open(path, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2, ensure_ascii=False)
    f.write("\n")
PY

echo "[sync] done. Review with: git status --short && git diff --stat"
