#!/bin/sh
# Fetch and build Beetle PSX (Mednafen's PlayStation, libretro core; software renderer) for the
# accurate-emulator check of the shipped discs (T490, docs/PLAY.md "Fast loading": the game must
# run on a real PlayStation, so `make accurate-check` plays boot, loads, the opening movie,
# battles and a save/Continue on a build in a second, more accurate emulator than PCSX ReARMed,
# with no speedups). Pinned commit; the source tree is deleted after the build.
set -eu
REV=${BEETLE_REV:-fb70b69a1aef1f60d9fc139ab7df34a5742ccdfd}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAIN=$(cd "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$ROOT/.git")/.." && pwd)
LOCAL=${FS7_LOCAL:-$MAIN/build}
SRC="$LOCAL/beetle-psx-src"
OUT="$LOCAL/cores"
rm -rf "$SRC"
git init -q "$SRC"
git -C "$SRC" remote add origin https://github.com/libretro/beetle-psx-libretro.git
git -C "$SRC" fetch -q --depth 1 origin "$REV"
git -C "$SRC" checkout -q --detach FETCH_HEAD
make -C "$SRC" -j"$(sysctl -n hw.ncpu)"
mkdir -p "$OUT"
cp "$SRC/mednafen_psx_libretro.dylib" "$OUT/.mednafen_psx_libretro.dylib.new"
mv -f "$OUT/.mednafen_psx_libretro.dylib.new" "$OUT/mednafen_psx_libretro.dylib"
rm -rf "$SRC"
echo "core: $OUT/mednafen_psx_libretro.dylib"
