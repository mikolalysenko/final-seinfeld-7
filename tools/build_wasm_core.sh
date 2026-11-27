#!/bin/sh
# Build the release player's emulator (T300): PCSX ReARMed at the commit the
# play server uses (sources.lock.json), compiled to WebAssembly with Emscripten
# and linked with our libretro frontend (src/fs7/play/player/core/fs7core.c).
# Same core and version as `make core`, so save states move between the play
# server and the browser.
#
# Emscripten and the core source live on the NAS cache ($FS7_PLAYER_CACHE,
# default ~/nas/mini/cache/fs7-player), never the local disk; the output
# (fs7core.js + fs7core.wasm, ~2 MB) goes to the shared local scratch
# ($FS7_LOCAL or the main checkout's build/)/cores/wasm/, next to the native core.
set -eu
REV=${PCSX_REV:-7b0e8f8fadfbce3d170d195b9d9eecaabfa08c8e}
EMSDK_VERSION=${EMSDK_VERSION:-4.0.15}
EMSDK_REV=${EMSDK_REV:-708dcbcc9ee23bc7d2dad44fc90db377e38b771c}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAIN=$(cd "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$ROOT/.git")/.." && pwd)
LOCAL=${FS7_LOCAL:-$MAIN/build}
CACHE=${FS7_PLAYER_CACHE:-$HOME/nas/mini/cache/fs7-player}
OUT="$LOCAL/cores/wasm"
PY=${EMSDK_PYTHON:-$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)}
export EMSDK_PYTHON="$PY"
GIT="git -c safe.directory=*"          # the NAS reports another owner

timeout 8 ls "$CACHE/.." >/dev/null || { echo "build_wasm_core.sh: the NAS cache ($CACHE) is not responding" >&2; exit 1; }
mkdir -p "$CACHE/src" "$OUT"

# 1. Emscripten (pinned emsdk + SDK version), once
if [ ! -x "$CACHE/emsdk/upstream/emscripten/emcc" ]; then
  rm -rf "$CACHE/emsdk"
  $GIT init -q "$CACHE/emsdk"
  $GIT -C "$CACHE/emsdk" remote add origin https://github.com/emscripten-core/emsdk.git
  $GIT -C "$CACHE/emsdk" fetch -q --depth 1 origin "$EMSDK_REV"
  $GIT -C "$CACHE/emsdk" checkout -q --detach FETCH_HEAD
  "$CACHE/emsdk/emsdk" install "$EMSDK_VERSION"
  "$CACHE/emsdk/emsdk" activate "$EMSDK_VERSION" >/dev/null
fi
# macOS writes AppleDouble ._ files on the NAS; emscripten imports every file in its ports dir
find "$CACHE/emsdk/upstream/emscripten" -name '._*' -delete 2>/dev/null || true
# shellcheck disable=SC1091
. "$CACHE/emsdk/emsdk_env.sh" >/dev/null 2>&1

# 2. the core at the pinned commit with our patches (tools/pcsx_rearmed/*.patch, as
# build_core.sh, then the browser-only ones in tools/pcsx_rearmed/wasm/: the drive that
# waits for a disc still streaming in, T507), as an emscripten static archive (its Makefile
# has the target); the cached source is keyed on the patches too, so a changed patch rebuilds it
PATCHES=$(cat "$ROOT"/tools/pcsx_rearmed/*.patch "$ROOT"/tools/pcsx_rearmed/wasm/*.patch 2>/dev/null | shasum | cut -c1-12)
SRC="$CACHE/src/pcsx_rearmed-$REV-p$PATCHES"
if [ ! -f "$SRC/pcsx_rearmed_libretro_emscripten.bc" ]; then
  rm -rf "$SRC"
  $GIT init -q "$SRC"
  $GIT -C "$SRC" remote add origin https://github.com/libretro/pcsx_rearmed.git
  $GIT -C "$SRC" fetch -q --depth 1 origin "$REV"
  $GIT -C "$SRC" checkout -q --detach FETCH_HEAD
  $GIT -C "$SRC" submodule update -q --init --depth 1
  find "$SRC" -name '._*' -delete 2>/dev/null || true
  for p in "$ROOT"/tools/pcsx_rearmed/*.patch "$ROOT"/tools/pcsx_rearmed/wasm/*.patch; do
    [ -f "$p" ] || continue
    $GIT -C "$SRC" apply --whitespace=nowarn "$p" ||
      { echo "build_wasm_core.sh: $p does not apply to PCSX ReARMed $REV" >&2; exit 1; }
  done
  emmake make -C "$SRC" -f Makefile.libretro platform=emscripten -j"$(sysctl -n hw.ncpu)"
fi

# 3. link with the frontend: one module for a classic worker (importScripts), no threads
TMP="$OUT/.build-$$"
mkdir -p "$TMP"
cp "$SRC/pcsx_rearmed_libretro_emscripten.bc" "$TMP/libpcsx.a"   # an ar archive despite the name
emcc -O3 -msimd128 \
  -I"$SRC/deps/libretro-common/include" \
  "$ROOT/src/fs7/play/player/core/fs7core.c" "$TMP/libpcsx.a" \
  -sUSE_ZLIB=1 -sMODULARIZE=1 -sEXPORT_NAME=FS7Core -sENVIRONMENT=worker \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=67108864 -sSTACK_SIZE=1048576 \
  -sFORCE_FILESYSTEM=1 -sEXIT_RUNTIME=0 -sINVOKE_RUN=0 \
  -sEXPORTED_FUNCTIONS=_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=FS,HEAPU8,HEAP16,HEAPU32,ccall,cwrap,UTF8ToString \
  -o "$TMP/fs7core.js"
REVS=$(printf %s "$REV" | cut -c1-7)
{ echo "{\"core\": \"pcsx_rearmed\", \"commit\": \"$REV\", \"emscripten\": \"$EMSDK_VERSION\","
  echo " \"built\": \"$(date +%Y-%m-%dT%H:%M:%S)\", \"frontend_sha1\": \"$(shasum "$ROOT/src/fs7/play/player/core/fs7core.c" | cut -c1-12)\", \"patches_sha1\": \"$PATCHES\","
  echo " \"wasm_bytes\": $(wc -c < "$TMP/fs7core.wasm" | tr -d ' '), \"version\": \"r26 $REVS\"}"; } > "$TMP/core.json"
mv -f "$TMP/fs7core.js" "$TMP/fs7core.wasm" "$TMP/core.json" "$OUT/"
rm -f "$TMP/libpcsx.a"
rmdir "$TMP"
echo "wasm core: $OUT/fs7core.wasm ($(wc -c < "$OUT/fs7core.wasm" | tr -d ' ') bytes)"
