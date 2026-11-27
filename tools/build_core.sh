#!/bin/sh
# Fetch and build the PCSX ReARMed libretro core used by `fs7 play`.
# Pinned in sources.lock.json; the source tree is deleted after the build.
set -eu
REV=${PCSX_REV:-7b0e8f8fadfbce3d170d195b9d9eecaabfa08c8e}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# the shared local scratch (fs7 config.LOCAL, docs/DISK.md): $FS7_LOCAL, else the main
# checkout's build/, so every worktree (on the NAS too) uses one core
MAIN=$(cd "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$ROOT/.git")/.." && pwd)
LOCAL=${FS7_LOCAL:-$MAIN/build}
SRC="$LOCAL/pcsx_rearmed-src"
OUT="$LOCAL/cores"
rm -rf "$SRC"
git init -q "$SRC"
git -C "$SRC" remote add origin https://github.com/libretro/pcsx_rearmed.git
git -C "$SRC" fetch -q --depth 1 origin "$REV"
git -C "$SRC" checkout -q --detach FETCH_HEAD
git -C "$SRC" submodule update -q --init --depth 1
# T133: retro_init() calls ptrace(PT_TRACE_ME) on every Apple platform ("magic
# sauce to make the dynarec work on iOS"). On macOS that makes the process
# that loads the core traced by its parent, so every signal it gets, even one
# it ignores (SIGPIPE from a viewer's dropped socket, SIGCHLD, SIGWINCH from
# a tmux resize), stops it and is reported to the parent as a stop: `uv run`
# then exits 1 and the kernel kills the orphaned process, subprocess reports
# -<signal>, a shell waits on it forever. Drop the call; fail if it moved.
LRC="$SRC/frontend/libretro.c"
grep -q 'syscall(SYS_ptrace, 0 /\*PTRACE_TRACEME\*/, 0, 0, 0);' "$LRC" ||
  { echo "build_core.sh: the PT_TRACE_ME call in $LRC moved; update the T133 patch" >&2; exit 1; }
sed -i '' 's|syscall(SYS_ptrace, 0 /\*PTRACE_TRACEME\*/, 0, 0, 0);|/* fs7 (T133): no PT_TRACE_ME on macOS */|' "$LRC"
# fs7 patches to the core (tools/pcsx_rearmed/*.patch, in name order; docs/PLAY.md "Fast
# loading"): fs7-fastcd.patch adds the pcsx_rearmed_fs7_fastcd option (off by default =
# the stock drive timing). The release player's core gets the same ones (build_wasm_core.sh).
for p in "$ROOT"/tools/pcsx_rearmed/*.patch; do
  git -C "$SRC" apply --whitespace=nowarn "$p" ||
    { echo "build_core.sh: $p does not apply to PCSX ReARMed $REV" >&2; exit 1; }
done
make -C "$SRC" -f Makefile.libretro -j"$(sysctl -n hw.ncpu)"
mkdir -p "$OUT"
# copy then rename: processes running the old core keep their mapped file
cp "$SRC/pcsx_rearmed_libretro.dylib" "$OUT/.pcsx_rearmed_libretro.dylib.new"
mv -f "$OUT/.pcsx_rearmed_libretro.dylib.new" "$OUT/pcsx_rearmed_libretro.dylib"
rm -rf "$SRC"
echo "core: $OUT/pcsx_rearmed_libretro.dylib"
