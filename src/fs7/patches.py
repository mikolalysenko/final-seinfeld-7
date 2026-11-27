"""Patches for bring-your-own-disc players (T021): xdelta from the base discs to a build.

    make patches                              # = uv run fs7 patches: this branch's build, out/<branch>/
    make release-patches                      # = uv run fs7 patches --release latest
    uv run fs7 patches --build main --out out/task-T021/patches

The release itself stays tailnet-only (the player); sharing beyond Mikola's
devices goes through these: one VCDIFF patch per disc from the verified base
disc (work/disc/ff7-disc{n}.bin, `fs7 discs`, config/discs.toml) to the built
.bin. A folder of patches holds:

    final-seinfeld-7-disc{1,2,3}.xdelta   the patches
    final-seinfeld-7-disc{1,2,3}.cue      cue sheets for the patched .bin files
    final-seinfeld-7.m3u                  the three cues, for multi-disc emulators
    SHA1SUMS.txt                          patched .bin and patch SHA-1s (`shasum -c` after patching)
    patches.json                          the same plus the base discs (name, serial, bytes, SHA-1)
    README.txt                            the player guide (docs/PATCHING.md "For players") + this build's numbers

Patches are made for the widest decoder support (xdelta 3.0.x, the GUI
patchers that bundle it, ROM Patcher JS): `-S none` (no secondary compression),
`-a -G` (xdelta 3.2's whole-file armor and new header off: the plain 3.0
format), and a source window covering the whole base disc, so files the build
moved still copy from the base. Every patch is then applied with the plain
command the guide gives players (`xdelta3 -d -s base patch out`) in a scratch
folder beside the output (on the NAS) and the result must match the build's
SHA-1; the scratch copies are deleted.

`make release` writes these into out/release/<version>/patches/ (fs7.release);
`--release VERSION` makes them for an existing release from its CHDs
(`chdman extractcd` into a scratch folder under out/release/, then deleted).
The demo disc (Demo: Reactor) is not patched: it is a player-only extra.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import config

DISC_NAME = "final-seinfeld-7-disc{n}"
M3U = "final-seinfeld-7.m3u"
GUIDE = "PATCHING.md"
XDELTA_ENCODE = ["-e", "-9", "-S", "none", "-a", "-G"]


class PatchError(RuntimeError):
    pass


def say(msg: str) -> None:
    print(msg, flush=True)


def redump_name(n: int) -> str:
    return f"Final Fantasy VII (USA) (Disc {n}).bin"


def base_discs() -> dict[int, dict]:
    """What a player must have: the base discs by Redump name, serial, size and SHA-1."""
    out = {}
    for n, info in config.discs().items():
        b = config.base_bin(n)
        out[n] = {"disc": n, "name": redump_name(n), "serial": info.get("serial"), "sha1": info["sha1"],
                  "bytes": b.stat().st_size if b.exists() else None}
    return out


def cue_text(bin_name: str) -> str:
    return f'FILE "{bin_name}" BINARY\n  TRACK 01 MODE2/2352\n    INDEX 01 00:00:00\n'


def xdelta(*args: str, cwd: Path | None = None) -> None:
    if shutil.which("xdelta3") is None:
        raise PatchError("xdelta3 not found (brew install xdelta; sources.lock.json)")
    p = subprocess.run(["xdelta3", *args], cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        raise PatchError(f"xdelta3 {' '.join(args)} failed ({p.returncode}): {p.stderr.strip()}")


def encode(base: Path, target: Path, patch: Path) -> None:
    window = 1 << max(26, (max(base.stat().st_size, 1) - 1).bit_length())  # whole base disc, a power of two
    tmp = patch.with_name(f".{patch.name}.tmp")
    xdelta(*XDELTA_ENCODE, "-B", str(window), "-f", "-s", str(base), str(target), str(tmp))
    os.replace(tmp, patch)


def decode(base: Path, patch: Path, out: Path) -> None:
    """Exactly the guide's command (no extra flags), so the check tests what a player runs."""
    xdelta("-d", "-s", str(base), str(patch), str(out))


def player_guide(markdown: str) -> str:
    m = re.search(r"^## For players\n(.*?)(?=^## |\Z)", markdown, re.M | re.S)
    if not m:
        raise PatchError(f"docs/{GUIDE} has no '## For players' section")
    return m.group(1).strip() + "\n"


def guide_text() -> str:
    """The public source distribution ships the player section on its own."""
    internal = config.ROOT / "docs" / GUIDE
    if internal.is_file():
        return player_guide(internal.read_text())
    return (config.ROOT / "PATCHING.txt").read_text()


def readme(manifest: dict) -> str:
    rows = ["Final Seinfeld 7 " + (manifest.get("version") or manifest.get("build") or "") +
            f" (commit {manifest.get('commit') or '?'}, built {manifest.get('built') or '?'})", "",
            "Patches: xdelta3 (VCDIFF) from the Final Fantasy VII (USA) discs to Final Seinfeld 7.", "",
            "You need (raw 2352-byte single-track .bin, SHA-1 must match exactly):"]
    for b in manifest["base"]:
        rows.append(f"  Disc {b['disc']}: {b['name']}  [{b['serial']}]  {b['bytes']} bytes  SHA-1 {b['sha1']}")
    rows += ["", "You get:"]
    for d in manifest["discs"]:
        rows.append(f"  {d['patch']} ({d['patch_bytes']} bytes, SHA-1 {d['patch_sha1']})")
        rows.append(f"    -> {d['file']}  {d['bytes']} bytes  SHA-1 {d['sha1']}")
    return "\n".join(rows) + "\n\n" + guide_text()


def write(images: dict[int, Path], dest: Path, info: dict | None = None, verify: bool = True, log=say) -> dict:
    """Patches from the base discs to `images` ({disc: built .bin}) into `dest`; returns the manifest."""
    if sorted(images) != [1, 2, 3]:
        raise PatchError(f"need the three discs, got {sorted(images)}")
    base = base_discs()
    for n in images:
        b = config.base_bin(n)
        if not config.readable(b):
            raise PatchError(f"base disc {n} not readable: {b} (make discs, or the NAS is not responding)")
        got = config.sha1(b)
        if got != base[n]["sha1"]:
            raise PatchError(f"base disc {n} is not the verified dump ({got}); run make discs")
    dest.mkdir(parents=True, exist_ok=True)
    scratch = dest.parent / f".{dest.name}-verify"
    discs = []
    try:
        for n in sorted(images):
            target, name = images[n], DISC_NAME.format(n=n)
            patch = dest / f"{name}.xdelta"
            t0 = time.time()
            log(f"disc {n}: xdelta {config.base_bin(n).name} -> {target}")
            encode(config.base_bin(n), target, patch)
            entry = {"disc": n, "file": f"{name}.bin", "bytes": target.stat().st_size, "sha1": config.sha1(target),
                     "patch": patch.name, "patch_bytes": patch.stat().st_size, "patch_sha1": config.sha1(patch),
                     "cue": f"{name}.cue", "base_sha1": base[n]["sha1"]}
            (dest / entry["cue"]).write_text(cue_text(entry["file"]))
            if verify:
                scratch.mkdir(parents=True, exist_ok=True)
                out = scratch / entry["file"]
                out.unlink(missing_ok=True)
                decode(config.base_bin(n), patch, out)
                got = config.sha1(out)
                out.unlink()
                if got != entry["sha1"]:
                    raise PatchError(f"disc {n}: the patched base is {got}, the build is {entry['sha1']}")
                entry["verified"] = True
            log(f"disc {n}: {patch.name} {entry['patch_bytes'] / 1e6:.1f} MB"
                + (", applied to the base disc: SHA-1 matches the build" if verify else "")
                + f" ({time.time() - t0:.0f} s)")
            discs.append(entry)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    manifest = {**(info or {}), "format": "xdelta3 (VCDIFF, -S none, 3.0-compatible header)",
                "base": [base[n] for n in sorted(base)], "discs": discs, "m3u": M3U}
    (dest / M3U).write_text("".join(d["cue"] + "\n" for d in discs))
    (dest / "SHA1SUMS.txt").write_text("".join(f"{d['sha1']}  {d['file']}\n" for d in discs)
                                       + "".join(f"{d['patch_sha1']}  {d['patch']}\n" for d in discs))
    (dest / "patches.json").write_text(json.dumps(manifest, indent=1))
    (dest / "README.txt").write_text(readme(manifest))
    for p in dest.glob("._*"):
        p.unlink()
    return manifest


def from_build(channel: str, dest: Path | None = None, verify: bool = True, log=say) -> dict:
    src = config.OUT / channel
    images = {n: src / f"{DISC_NAME.format(n=n)}.bin" for n in (1, 2, 3)}
    missing = [str(p) for p in images.values() if not p.exists()]
    if missing:
        raise PatchError(f"no build: {', '.join(missing)} (make build)")
    reports = {}
    for n, image in images.items():
        report = image.with_suffix(".json")
        if report.exists():
            data = json.loads(report.read_text())
            if data.get("disc", n) != n:
                raise PatchError(f"{report.name}: expected build report for disc {n}")
            reports[n] = data
    revisions = {n: data["commit"] for n, data in reports.items() if data.get("commit")}
    if len(set(revisions.values())) > 1:
        raise PatchError(f"mixed disc builds: {revisions}; rebuild the three discs from the same checkout")
    # Older channels have no reports. They can still make local patches, but a
    # revision is only known for the whole set when all three discs recorded it.
    commit = revisions.get(1) if len(revisions) == 3 else None
    return write(images, dest or src / "patches",
                 {"build": channel, "commit": commit, "built": reports.get(1, {}).get("built")},
                 verify, log)


def from_release(version: str = "latest", dest: Path | None = None, verify: bool = True, log=say) -> dict:
    """Patches for an existing release, from its CHDs (extracted to a scratch folder, then deleted)."""
    from . import release as REL
    if shutil.which("chdman") is None:
        raise PatchError("chdman not found (brew install rom-tools)")
    if version == "latest":
        version = json.loads((REL.root() / "latest.json").read_text())["folder"]
    rel = REL.root() / version
    manifest = json.loads((rel / "manifest.json").read_text())
    scratch = REL.root() / f".patches-{version}-{os.getpid()}"
    try:
        scratch.mkdir(parents=True)
        images = {}
        for d in manifest["discs"]:
            bin_path = scratch / d["file"].replace(".chd", ".bin")
            log(f"disc {d['disc']}: chdman extractcd {d['file']}")
            subprocess.run(["chdman", "extractcd", "-i", str(rel / d["file"]), "-o", str(bin_path.with_suffix(".cue")),
                            "-ob", str(bin_path), "-f"], check=True, capture_output=True)
            if d.get("bin_sha1") and config.sha1(bin_path) != d["bin_sha1"]:
                raise PatchError(f"disc {d['disc']}: the CHD does not extract to the released .bin")
            images[d["disc"]] = bin_path
        info = {"version": manifest["version"], "commit": manifest.get("commit"), "built": manifest.get("built")}
        return write(images, dest or rel / "patches", info, verify, log)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="fs7 patches", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--build", help="build channel under out/ (default: this branch's, as make build writes it)")
    g.add_argument("--release", help="a release version under out/release/, or 'latest'")
    ap.add_argument("--out", type=Path, help="default: <build>/patches or <release>/patches")
    ap.add_argument("--no-verify", action="store_true", help="skip applying each patch to its base disc")
    a = ap.parse_args(argv)
    try:
        if a.release:
            m = from_release(a.release, a.out, not a.no_verify)
        else:
            from .tasks import channel
            m = from_build(a.build or channel(), a.out, not a.no_verify)
    except (PatchError, subprocess.CalledProcessError, OSError) as e:
        print(f"fs7 patches: {e}", file=sys.stderr)
        return 1
    total = sum(d["patch_bytes"] for d in m["discs"])
    print(f"patches: {total / 1e6:.1f} MB for three discs")
    return 0
