#!/usr/bin/env bash
# G3 smoke test v2 driver — code only, zero model calls.
# Four arms, each on its own data root: A1 (core, journal off), A2 (core,
# journal on), S1 (stock), S2 (stock + stock auto-capture). Every tool on each
# arm's list is called, and a strace syscall audit proves no write outside the
# arm's root and no touch (read or write) of any other arm's root.
# Expects: $VENV (Python 3.13 venv with mempalace==3.8.0 + core overlay + core .pth)
#          $STOCK_VENV (Python 3.13 venv with mempalace==3.8.0 from requirements.lock, untouched)
#          $MODEL_SRC (all-MiniLM-L6-v2 ONNX dir, hashed below)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE=/tmp/g3smoke2
VENV="${VENV:?}"; STOCK_VENV="${STOCK_VENV:?}"; MODEL_SRC="${MODEL_SRC:?}"
[ -d "$BASE" ] && chmod -R u+w "$BASE"; rm -rf "$BASE"; mkdir -p "$BASE/model/chroma/onnx_models/all-MiniLM-L6-v2" "$BASE/cwd"
cp -r "$MODEL_SRC"/. "$BASE/model/chroma/onnx_models/all-MiniLM-L6-v2/"
chmod -R a-w "$BASE/model" "$BASE/cwd"   # shared model is read-only; cwd is read-only so any relative write fails loudly

echo "== embedding model files (read-only, shared) =="
( cd "$BASE/model/chroma/onnx_models/all-MiniLM-L6-v2" && sha256sum onnx.tar.gz onnx/* )
echo "== overlay as installed =="
SP="$("$VENV/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"
( cd "$SP/mempalace" && sha256sum miner.py searcher.py knowledge_graph.py )
echo "== stock venv (untouched) =="
SSP="$("$STOCK_VENV/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"
( cd "$SSP/mempalace" && sha256sum miner.py searcher.py knowledge_graph.py mcp_server.py convo_miner.py )
TRACE=open,openat,creat,mkdir,mkdirat,rename,renameat,renameat2,unlink,unlinkat,link,linkat,symlink,symlinkat,truncate,rmdir,stat,newfstatat,access,faccessat2

run_arm() {  # arm marker other_arm other_marker journal
  local D="$BASE/arm_$1"
  mkdir -p "$D/home/.cache" "$D/tmp"
  ln -s "$BASE/model/chroma" "$D/home/.cache/chroma"
  ( cd "$BASE/cwd" && env -i PATH=/usr/bin:/bin HOME="$D/home" TMPDIR="$D/tmp" \
      AEDELGARD_DATA_DIR="$D" MEMPALACE_PATH="$D/palace" PALACE_ARCHIVE_ROOT="$D/archive" \
      PALACE_WAKE_UP_FILE="$D/wake_up.md" MEMPALACE_EMBEDDING_MODEL=minilm MEMPALACE_EMBEDDING_DEVICE=cpu \
      strace -f -y -qq -o "$BASE/strace_$1.log" -e trace=$TRACE \
      "$VENV/bin/python" "$HERE/smoke_arm.py" "$1" "$2" "$3" "$4" "$5" )
}
run_stock() {  # arm marker other_arm other_marker autocapture
  local D="$BASE/arm_$1"
  mkdir -p "$D/home/.cache" "$D/tmp"
  ln -s "$BASE/model/chroma" "$D/home/.cache/chroma"
  ( cd "$BASE/cwd" && env -i PATH=/usr/bin:/bin HOME="$D/home" TMPDIR="$D/tmp" \
      G3_DATA_ROOT="$D" MEMPALACE_PALACE_PATH="$D/palace" MEMPALACE_EMBEDDING_MODEL=minilm MEMPALACE_EMBEDDING_DEVICE=cpu \
      strace -f -y -qq -o "$BASE/strace_$1.log" -e trace=$TRACE \
      "$STOCK_VENV/bin/python" "$HERE/smoke_stock.py" "$1" "$2" "$3" "$4" "$5" )
}
run_arm A1 ZQXMARKA1 A2 ZQXMARKA2 off
run_arm A2 ZQXMARKA2 A1 ZQXMARKA1 on
run_stock S1 ZQXMARKS1 S2 ZQXMARKS2 off
run_stock S2 ZQXMARKS2 S1 ZQXMARKS1 on
for a in A1 A2 S1 S2; do
  others=(); for o in A1 A2 S1 S2; do [ "$o" != "$a" ] && others+=("$BASE/arm_$o"); done
  "$VENV/bin/python" "$HERE/audit_writes.py" "$BASE/strace_$a.log" "$BASE/arm_$a" "${others[@]}"
done
echo "SMOKE_V2_ALL_OK"
