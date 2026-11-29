"""Build and publish the standalone GitHub Pages WASM player (T636).

    uv run fs7 ghpages                        # stage + verify + push latest release -> gh-pages
    uv run fs7 ghpages --release 0.38.0       # a specific release version or folder path
    uv run fs7 ghpages --no-push              # build & bit-exact verify without pushing
    uv run fs7 release --gh-pages             # cut a release and sync gh-pages afterwards

Packages the three release CHDs into deduplicated <=44 MiB shards (aligned to
64 KiB cache chunks) + game.json + fs7core.{js,wasm} + the clean standalone
browser/mobile player on a single-commit orphan `gh-pages` branch, verifying
bit-exact SHA-1 reconstruction of every disc before pushing ONLY `gh-pages`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ... import config

STATIC = Path(__file__).parent / "static"
MEDIA = Path(__file__).resolve().parents[4] / "release" / "github" / "media"
DEFAULT_REMOTE = "https://github.com/mikolalysenko/final-seinfeld-7.git"
DEFAULT_BRANCH = "gh-pages"
AUTHOR = ("Mikola Lysenko", "mikolalysenko@users.noreply.github.com")

CHUNK_BYTES = 65536                  # 64 KiB streaming/OPFS chunk size
SHARD_CHUNKS = 704                   # 44 MiB = 46,137,344 bytes (< 50 MB GitHub warning)
SHARD_BYTES = CHUNK_BYTES * SHARD_CHUNKS
MAX_FILE_BYTES = 50_000_000          # keep every file under GitHub's 50 MB warning (hard limit 100 MB)
MAX_SITE_BYTES = 1_000_000_000       # GitHub Pages 1 GB published site limit


class PublishError(RuntimeError):
    pass


# ---------------------------------------------------------------- pure-Python CHD v5 hunk map parser
class _BitStream:
    __slots__ = ("data", "pos", "buf", "bits", "length")

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.buf = 0
        self.bits = 0
        self.length = len(data)

    def read(self, n: int) -> int:
        if n == 0:
            return 0
        while self.bits < n:
            if self.pos < self.length:
                self.buf = (self.buf << 8) | self.data[self.pos]
            else:
                self.buf <<= 8
            self.pos += 1
            self.bits += 8
        self.bits -= n
        val = (self.buf >> self.bits) & ((1 << n) - 1)
        self.buf &= (1 << self.bits) - 1
        return val

    def peek(self, n: int) -> int:
        while self.bits < n:
            if self.pos < self.length:
                self.buf = (self.buf << 8) | self.data[self.pos]
            else:
                self.buf <<= 8
            self.pos += 1
            self.bits += 8
        return (self.buf >> (self.bits - n)) & ((1 << n) - 1)

    def drop(self, n: int) -> None:
        self.bits -= n
        self.buf &= (1 << self.bits) - 1


def _decode_rle_huffman(bs: _BitStream, numcodes: int = 16, maxbits: int = 8) -> list[tuple[int, int]]:
    """Decode libchdr's RLE-encoded canonical Huffman tree into a 2**maxbits lookup table of (symbol, bitlen)."""
    numbits = 5 if maxbits >= 16 else (4 if maxbits >= 8 else 3)
    lengths = [0] * numcodes
    idx = 0
    while idx < numcodes:
        nb = bs.read(numbits)
        if nb != 1:
            lengths[idx] = nb
            idx += 1
        else:
            nb = bs.read(numbits)
            if nb == 1:
                lengths[idx] = 1
                idx += 1
            else:
                rep = bs.read(numbits) + 3
                if idx + rep > numcodes:
                    raise PublishError("corrupt CHD v5 Huffman tree (RLE overflow)")
                for _ in range(rep):
                    lengths[idx] = nb
                    idx += 1

    # Assign MAME/libchdr canonical codes (longest codes start at 0, down to 1)
    bithisto = [0] * (maxbits + 1)
    for ln in lengths:
        if ln > maxbits:
            raise PublishError(f"corrupt CHD v5 Huffman code length {ln} > {maxbits}")
        if ln > 0:
            bithisto[ln] += 1
    curstart = 0
    for codelen in range(maxbits, 0, -1):
        nextstart = (curstart + bithisto[codelen]) >> 1
        if codelen != 1 and nextstart * 2 != curstart + bithisto[codelen]:
            raise PublishError("corrupt CHD v5 Huffman code lengths")
        bithisto[codelen] = curstart
        curstart = nextstart

    table = [(0, 0)] * (1 << maxbits)
    for sym, ln in enumerate(lengths):
        if ln == 0:
            continue
        c = bithisto[ln]
        bithisto[ln] += 1
        shift = maxbits - ln
        start = c << shift
        end = start + (1 << shift)
        entry = (sym, ln)
        for k in range(start, end):
            table[k] = entry
    return table


def chd_v5_hunks(path: Path) -> list[tuple[int, int]]:
    """Return exact (file_offset, byte_length) for every stored hunk in a CHD v5 image."""
    with path.open("rb") as f:
        hdr = f.read(124)
        if len(hdr) < 124 or hdr[:8] != b"MComprHD":
            raise PublishError(f"{path}: not a CHD file")
        hlen, ver = struct.unpack_from(">II", hdr, 8)
        if ver != 5 or hlen != 124:
            raise PublishError(f"{path}: expected CHD v5 (got v{ver}, header {hlen})")
        comp0 = struct.unpack_from(">I", hdr, 16)[0]
        logical, mapoff, _metaoff, hunkbytes, _unitbytes = struct.unpack_from(">QQQII", hdr, 32)
        hunkcount = (logical + hunkbytes - 1) // hunkbytes

        if comp0 == 0:
            f.seek(mapoff)
            raw = f.read(4 * hunkcount)
            hunks: list[tuple[int, int]] = []
            for i in range(hunkcount):
                b = struct.unpack_from(">I", raw, 4 * i)[0]
                if b:
                    hunks.append((b * hunkbytes, hunkbytes))
            return hunks

        f.seek(mapoff)
        mh = f.read(16)
        mapbytes = struct.unpack_from(">I", mh, 0)[0]
        firstoffs = int.from_bytes(mh[4:10], "big")
        lengthbits, selfbits, parentbits = mh[12], mh[13], mh[14]
        comp_map = f.read(mapbytes)

    bs = _BitStream(comp_map)
    table = _decode_rle_huffman(bs, 16, 8)

    def huff_one() -> int:
        sym, ln = table[bs.peek(8)]
        bs.drop(ln)
        return sym

    types = bytearray(hunkcount)
    rep = 0
    last = 0
    for i in range(hunkcount):
        if rep > 0:
            types[i] = last
            rep -= 1
        else:
            v = huff_one()
            if v == 7:        # COMPRESSION_RLE_SMALL
                types[i] = last
                rep = 2 + huff_one()
            elif v == 8:      # COMPRESSION_RLE_LARGE
                types[i] = last
                rep = 2 + 16 + (huff_one() << 4)
                rep += huff_one()
            else:
                types[i] = last = v

    cur = firstoffs
    hunks = []
    for t in types:
        if t <= 3:            # COMPRESSION_TYPE_0..3
            ln = bs.read(lengthbits)
            bs.read(16)       # crc16
            if ln:
                hunks.append((cur, ln))
            cur += ln
        elif t == 4:          # COMPRESSION_NONE
            bs.read(16)
            hunks.append((cur, hunkbytes))
            cur += hunkbytes
        elif t == 5:          # COMPRESSION_SELF
            bs.read(selfbits)
        elif t == 6:          # COMPRESSION_PARENT
            bs.read(parentbits)
        # 9..13 (SELF_0, SELF_1, PARENT_SELF, PARENT_0, PARENT_1): zero extra bits

    if cur != mapoff:
        raise PublishError(f"{path}: CHD v5 map end ({cur}) != mapoffset ({mapoff})")
    return hunks


# ---------------------------------------------------------------- deduplicated shard packager
def resolve_release(release: str | Path = "latest") -> Path:
    """Resolve 'latest', a version folder name under out/release/, or a direct path to a release folder."""
    p = Path(release).expanduser()
    if p.is_dir() and (p / "manifest.json").is_file():
        return p.resolve()
    rel_root = config.OUT / "release"
    if str(release) == "latest":
        lj = rel_root / "latest.json"
        if not lj.is_file():
            raise PublishError(f"no {lj} (run `make release` or pass a release folder path)")
        folder = json.loads(lj.read_text())["folder"]
        p = rel_root / folder
    else:
        p = rel_root / str(release)
    if not (p / "manifest.json").is_file():
        raise PublishError(f"release folder has no manifest.json: {p}")
    return p.resolve()


def _verify_shards(site: Path, game_meta: dict, log=print) -> None:
    shard_bytes = game_meta["shardBytes"]
    shards = game_meta["shards"]
    fps = [(site / s["file"]).open("rb") for s in shards]
    try:
        for d in game_meta["discs"]:
            h = hashlib.sha1()
            cur = 0
            for disc_off, pool_off, length in d["extents"]:
                if disc_off != cur:
                    raise PublishError(f"disc {d['disc']}: extent gap at {cur} != {disc_off}")
                rem, p = length, pool_off
                while rem > 0:
                    si = p // shard_bytes
                    so = p % shard_bytes
                    take = min(rem, shards[si]["bytes"] - so)
                    fp = fps[si]
                    fp.seek(so)
                    buf = fp.read(take)
                    if len(buf) != take:
                        raise PublishError(f"disc {d['disc']}: short read on shard {si}")
                    h.update(buf)
                    p += take
                    rem -= take
                cur += length
            if cur != d["bytes"]:
                raise PublishError(f"disc {d['disc']}: reconstructed {cur} bytes != {d['bytes']}")
            got = h.hexdigest()
            if d.get("sha1") and got != d["sha1"]:
                raise PublishError(f"disc {d['disc']}: reconstructed SHA-1 {got} != {d['sha1']}")
            log(f"  verified disc {d['disc']}: {cur:,} B, SHA-1 {got}")
    finally:
        for fp in fps:
            fp.close()


def _purge_appledouble(root: Path) -> None:
    for p in root.rglob("._*"):
        p.unlink(missing_ok=True)


def _copy_media(stage_dir: Path, media_dir: Path | None = None) -> None:
    """Copy public game media (animated title card, promo GIFs, screenshots) into `stage_dir/media`."""
    src_root = MEDIA if media_dir is None else media_dir
    dst_root = stage_dir / "media"
    if dst_root.exists():
        shutil.rmtree(dst_root, ignore_errors=True)
    if not src_root.is_dir():
        return
    for src in sorted(src_root.rglob("*")):
        if src.is_dir() or src.name.startswith("._") or src.name == ".DS_Store":
            continue
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _copy_static(stage_dir: Path) -> None:
    """Copy standalone static player files from Forgejo source into `stage_dir`."""
    for src in sorted(STATIC.rglob("*")):
        if src.is_dir() or src.name.startswith("._"):
            continue
        rel = src.relative_to(STATIC)
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (stage_dir / ".nojekyll").write_bytes(b"")


def _check_limits(stage_dir: Path) -> tuple[list[Path], int, Path]:
    files = sorted(
        p for p in stage_dir.rglob("*")
        if p.is_file() and not any(x.startswith(".git") for x in p.parts) and not p.name.startswith("._")
    )
    total_bytes = sum(p.stat().st_size for p in files)
    biggest = max(files, key=lambda p: p.stat().st_size)
    if biggest.stat().st_size >= MAX_FILE_BYTES:
        raise PublishError(f"{biggest.name} is {biggest.stat().st_size:,} B (>= {MAX_FILE_BYTES:,} B limit)")
    if total_bytes >= MAX_SITE_BYTES:
        raise PublishError(f"site is {total_bytes:,} B (>= {MAX_SITE_BYTES:,} B GitHub Pages 1 GB limit)")
    return files, total_bytes, biggest


def stage_site(release_dir: Path, stage_dir: Path, *, verify: bool = True, media_dir: Path | None = None,
               log=print) -> dict:
    """Pack a release folder into a clean static GitHub Pages tree in `stage_dir`."""
    manifest = json.loads((release_dir / "manifest.json").read_text())
    disc_metas = manifest.get("discs") or []
    if not disc_metas:
        raise PublishError(f"{release_dir / 'manifest.json'} lists no discs")

    core_src = release_dir / "core"
    if not (core_src / "fs7core.wasm").is_file():
        core_src = config.LOCAL / "cores" / "wasm"
    for name in ("fs7core.js", "fs7core.wasm"):
        if not (core_src / name).is_file():
            raise PublishError(f"missing {name} in {core_src} (run `make wasm-core`)")

    # Reset stage_dir cleanly (ignore_errors handles macOS NFS ._ files vanishing alongside parents)
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    data_dir = stage_dir / "data"
    data_dir.mkdir(exist_ok=True)

    # Deduplicate CHDs at exact hunk granularity into <=44 MiB shards
    pool_map: dict[bytes, tuple[int, int]] = {}
    pool_pos = 0
    shard_idx = 0
    shard_off = 0
    shard_fp = None
    shards: list[dict] = []
    pool_hasher = hashlib.sha1()

    def open_next_shard() -> None:
        nonlocal shard_idx, shard_off, shard_fp
        if shard_fp is not None:
            shard_fp.close()
            shards.append({"file": f"data/p{shard_idx:02d}.bin", "bytes": shard_off})
            shard_idx += 1
            shard_off = 0
        shard_fp = (data_dir / f"p{shard_idx:02d}.bin").open("wb")

    def write_pool(data: bytes) -> None:
        nonlocal pool_pos, shard_off
        pool_hasher.update(data)
        mv = memoryview(data)
        written = 0
        total = len(mv)
        while written < total:
            if shard_fp is None or shard_off == SHARD_BYTES:
                open_next_shard()
            take = min(total - written, SHARD_BYTES - shard_off)
            shard_fp.write(mv[written : written + take])
            shard_off += take
            written += take
        pool_pos += total

    discs_out: list[dict] = []
    try:
        for dm in disc_metas:
            chd = release_dir / dm["file"]
            if not chd.is_file():
                raise PublishError(f"missing disc CHD: {chd}")
            hunks = chd_v5_hunks(chd)
            sz = chd.stat().st_size
            segs: list[tuple[int, int]] = []
            pos = 0
            for off, ln in hunks:
                if off > pos:
                    segs.append((pos, off - pos))
                segs.append((off, ln))
                pos = off + ln
            if pos < sz:
                segs.append((pos, sz - pos))

            extents: list[list[int]] = []
            added = reused = 0
            with chd.open("rb") as f:
                for off, ln in segs:
                    f.seek(off)
                    data = f.read(ln)
                    if len(data) != ln:
                        raise PublishError(f"{chd}: short read at {off}")
                    h = hashlib.blake2b(data, digest_size=24).digest()
                    hit = pool_map.get(h)
                    if hit is not None and hit[1] == ln:
                        poff = hit[0]
                        reused += ln
                    else:
                        poff = pool_pos
                        pool_map[h] = (poff, ln)
                        write_pool(data)
                        added += ln
                    if extents and extents[-1][0] + extents[-1][2] == off and extents[-1][1] + extents[-1][2] == poff:
                        extents[-1][2] += ln
                    else:
                        extents.append([off, poff, ln])
            log(f"disc {dm['disc']}: {sz:,} B (+{added / 1e6:.2f} MB new, {reused / 1e6:.2f} MB reused, {len(extents)} extents)")
            discs_out.append({
                "disc": dm["disc"],
                "file": dm["file"],
                "bytes": sz,
                "sha1": dm.get("sha1", ""),
                "extents": extents,
            })
    finally:
        if shard_fp is not None:
            shard_fp.close()
            shards.append({"file": f"data/p{shard_idx:02d}.bin", "bytes": shard_off})

    version = str(manifest.get("version") or release_dir.name)
    commit = str(manifest.get("commit") or "")
    game_meta = {
        "version": version,
        "commit": commit,
        "poolId": f"{version}-{pool_hasher.hexdigest()[:12]}",
        "chunkBytes": CHUNK_BYTES,
        "shardBytes": SHARD_BYTES,
        "poolBytes": pool_pos,
        "m3u": manifest.get("m3u") or "final-seinfeld-7.m3u",
        "shards": shards,
        "discs": discs_out,
    }
    (stage_dir / "game.json").write_text(json.dumps(game_meta, separators=(",", ":")))

    # Copy WASM core
    core_dst = stage_dir / "core"
    core_dst.mkdir()
    for name in ("fs7core.js", "fs7core.wasm"):
        shutil.copy2(core_src / name, core_dst / name)

    # Copy public game media + standalone static player files (static lays media/index.html on top)
    _copy_media(stage_dir, media_dir)
    _copy_static(stage_dir)
    _purge_appledouble(stage_dir)

    # Verify GitHub Pages size limits
    files, total_bytes, biggest = _check_limits(stage_dir)

    log(f"staged {len(files)} files ({total_bytes / 1e6:.2f} MB / {total_bytes / 1048576:.2f} MiB, "
        f"max {biggest.stat().st_size / 1e6:.2f} MB) -> {stage_dir}")

    if verify:
        _verify_shards(stage_dir, game_meta, log=log)

    return {"version": version, "commit": commit, "files": len(files), "bytes": total_bytes,
            "shards": len(shards), "stage": str(stage_dir), "meta": game_meta}


def _say(msg: str) -> None:
    print(msg, flush=True)


def _git(cwd: Path, *args: str) -> str:
    p = subprocess.run(
        ["git", "-c", "safe.directory=*", "-c", "core.compression=0",
         "-c", "core.fsync=none", "-c", "core.fsyncObjectFiles=false", *args],
        cwd=cwd, capture_output=True, text=True,
    )
    if p.returncode:
        raise PublishError(f"git {' '.join(args)} failed ({p.returncode}): {(p.stderr or p.stdout).strip()}")
    return p.stdout.strip()


def _build_orphan_pack(stage: Path, repo: Path, branch: str, message: str, log=_say) -> str:
    """Stream all staged site files into a single-commit orphan branch packfile via `git fast-import`.

    Using `fast-import` with `transfer.unpackLimit=1` avoids loose object creation (slow on NFS)
    and never leaves macOS AppleDouble files in git history.
    """
    _git(stage, "init", "--bare", "-q", "-b", branch, str(repo))
    files = sorted(
        p for p in stage.rglob("*")
        if p.is_file() and not any(part.startswith(".git") for part in p.parts) and not p.name.startswith("._")
    )
    log(f"packing {len(files)} files into orphan branch {branch}...")
    proc = subprocess.Popen(
        [
            "git", "-c", "safe.directory=*", "-c", "pack.compression=0",
            "-c", "core.fsync=none", "-c", "transfer.unpackLimit=1", "-c", "fastimport.unpackLimit=1",
            "--git-dir", str(repo), "fast-import", "--quiet",
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    ts = int(time.time())
    msg_bytes = (message.rstrip("\n") + "\n").encode()
    header = (
        f"commit refs/heads/{branch}\n"
        f"author {AUTHOR[0]} <{AUTHOR[1]}> {ts} +0000\n"
        f"committer {AUTHOR[0]} <{AUTHOR[1]}> {ts} +0000\n"
        f"data {len(msg_bytes)}\n"
    ).encode() + msg_bytes
    proc.stdin.write(header)
    for f in files:
        rel = f.relative_to(stage).as_posix()
        sz = f.stat().st_size
        proc.stdin.write(f"M 100644 inline {rel}\ndata {sz}\n".encode())
        with f.open("rb") as fp:
            while chunk := fp.read(1 << 20):
                proc.stdin.write(chunk)
        proc.stdin.write(b"\n")
    proc.stdin.write(b"\ndone\n")
    proc.stdin.close()
    rc = proc.wait()
    if rc:
        raise PublishError(f"git fast-import failed ({rc})")
    return _git(repo, "--git-dir", str(repo), "rev-parse", "--short", f"refs/heads/{branch}")


def publish(release: str | Path = "latest", *, remote: str | None = None, branch: str = DEFAULT_BRANCH,
            stage_dir: Path | None = None, verify: bool = True, push: bool = True,
            reuse_stage: bool = False, media_dir: Path | None = None, log=_say) -> dict:
    """Stage a minimal orphan `gh-pages` branch and push ONLY that branch to GitHub."""
    stage = (stage_dir or config.OUT / "gh-pages-stage").resolve()
    remote = remote or os.environ.get("FS7_GHPAGES_REMOTE") or DEFAULT_REMOTE

    if reuse_stage and (stage / "game.json").is_file():
        _copy_media(stage, media_dir)
        _copy_static(stage)
        _purge_appledouble(stage)
        meta = json.loads((stage / "game.json").read_text())
        files, total_bytes, _ = _check_limits(stage)
        info = {"version": meta["version"], "commit": meta.get("commit", ""), "files": len(files),
                "bytes": total_bytes, "shards": len(meta["shards"]),
                "stage": str(stage), "meta": meta}
        if verify:
            _verify_shards(stage, meta, log=log)
    else:
        rel_dir = resolve_release(release)
        info = stage_site(rel_dir, stage, verify=verify, media_dir=media_dir, log=log)
    _purge_appledouble(stage)

    msg = f"Publish Final Seinfeld 7 {info['version']}" + (f" ({info['commit']})" if info["commit"] else "")
    # Assemble the ephemeral bare packfile on local disk (fast APFS, zero NFS link/fsync stalls)
    # and delete it immediately after pushing so net local disk footprint stays 0 bytes.
    with tempfile.TemporaryDirectory(prefix="fs7-ghpages-git-") as tmp_git:
        repo = Path(tmp_git) / "repo.git"
        sha = _build_orphan_pack(stage, repo, branch, msg, log=log)
        info["gh_pages_commit"] = sha

        if push:
            log(f"pushing orphan {branch} ({sha}, {info['bytes'] / 1e6:.2f} MB) -> {remote}")
            p = subprocess.run(
                [
                    "git", "-c", "safe.directory=*", "-c", "core.compression=0", "-c", "pack.compression=0",
                    "-c", "core.fsync=none", "-c", "http.postBuffer=524288000",
                    "--git-dir", str(repo),
                    "push", "--force", "--progress", remote, f"refs/heads/{branch}:refs/heads/{branch}",
                ],
            )
            if p.returncode:
                raise PublishError(f"git push to {remote} ({branch}) failed ({p.returncode})")
            info["pushed"] = True
            info["remote"] = remote
            info["branch"] = branch
        else:
            info["pushed"] = False
    return info


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="fs7 ghpages", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="latest",
                    help="release version under out/release/, 'latest', or path to a release folder")
    ap.add_argument("--remote", default=None,
                    help=f"Git remote URL (default: $FS7_GHPAGES_REMOTE or {DEFAULT_REMOTE})")
    ap.add_argument("--branch", default=DEFAULT_BRANCH, help=f"target branch (default: {DEFAULT_BRANCH})")
    ap.add_argument("--stage", type=Path, default=None, help="staging directory (default: out/gh-pages-stage)")
    ap.add_argument("--reuse-stage", action="store_true",
                    help="reuse existing verified shards in --stage and refresh static player files only")
    ap.add_argument("--no-verify", action="store_true", help="skip SHA-1 reconstruction verification")
    ap.add_argument("--no-push", action="store_true", help="stage and commit locally without pushing")
    a = ap.parse_args(argv)
    try:
        publish(a.release, remote=a.remote, branch=a.branch, stage_dir=a.stage,
                verify=not a.no_verify, push=not a.no_push, reuse_stage=a.reuse_stage)
    except (PublishError, OSError) as e:
        print(f"fs7 ghpages: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
