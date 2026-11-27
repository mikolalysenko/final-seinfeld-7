"""A Snap!'s byte patches: its effect file's code and the battle cameras' waits (T326; docs/LIMITS.md "Snaps").

The effect program keeps its own clock (T315): a longer clip makes the Snap! wait, but the effect's threads still
move the actors, throw, explode and hit at FF7's step counts, and the camera script cuts on its own waits. To give a
Snap! a new pause *inside* the effect (Elaine's Jujyfruits: she stops mid-air for four seconds), its look carries
the patches that move those step counts, checked against FF7's bytes so they can only apply where they were found:

* `code`: [{"at": "0x8af8", "old": "3000", "new": "6c00", "about": "..."}] bytes of the effect file (MAGIC/<effect>.BIN,
  file offsets; the overlay's code addresses are 0x801B0000 + offset for TIFA.BIN), replaced in place;
* `camera`: [{"id": 68, "script": 1, "wait": 0, "old": 43, "new": 103}] the n-th wait (`F5 nn F4`, from 0) of camera
  `id`'s script in table `script` (0 and 1: the battle's two camera interpreters, focus and position) in every
  STAGE*/CAMDAT*.LZS of the disc (the battle loads one at 0x801A0000; its header holds the tables' addresses, a
  table entry per camera id and variant, 3 variants). A camera id is shared by every attack whose record names it:
  `check` refuses one that another limit, KERNEL attack or enemy attack uses. Optional `file`
  selects an exact disc path when formation-specific scripts have different instruction layouts;
* `battle`: [{"at": "0x800a27c4", "old": "...", "new": "...", "about": "..."}] bytes of the battle module BATTLE.X
  (decoded; `at` is its RAM address, loaded at 0x800A0000), checked against FF7's: a Snap!'s battle-code hook
  (T388 Double Dip: docs/LIMITS.md "Double Dip"). Two looks may write the same bytes (a shared stub), never
  different ones; `battle_patches` refuses an overlap.
"""

from __future__ import annotations

import re

WAIT = re.compile(rb"\xF5(.)\xF4", re.S)


def _hexbytes(v, what: str) -> bytes:
    try:
        return bytes.fromhex(str(v).replace(" ", ""))
    except ValueError:
        raise ValueError(f"{what}: {v!r} is not hex") from None


def effect(blob: bytes, looks) -> tuple[bytes, list[str]]:
    """`blob` (FF7's effect file) with every look's `code` patches; returns it and what was done."""
    out = bytearray(blob)
    done = []
    for lk in looks:
        for p in lk.data.get("code") or []:
            at = int(str(p["at"]), 0)
            old, new = _hexbytes(p["old"], "code old"), _hexbytes(p["new"], "code new")
            if len(old) != len(new):
                raise ValueError(f"code at {at:#x}: old and new differ in length")
            if bytes(out[at:at + len(old)]) != old:
                raise ValueError(f"code at {at:#x}: the file has {bytes(out[at:at + len(old)]).hex()}, "
                                 f"the patch expects {old.hex()}")
            out[at:at + len(new)] = new
            done.append(f"{at:#x}")
    return bytes(out), done


BATTLE_MODULE = "BATTLE/BATTLE.X"
BATTLE_BASE = 0x800A0000


def battle_patches(looks) -> list[tuple[int, bytes, bytes, str]]:
    """Every look's `battle` patches as (module offset, old, new, who), refusing two that overlap with different
    bytes."""
    out: list[tuple[int, bytes, bytes, str]] = []
    for lk in looks:
        for p in lk.data.get("battle") or []:
            at = int(str(p["at"]), 0) - BATTLE_BASE
            old, new = _hexbytes(p["old"], "battle old"), _hexbytes(p["new"], "battle new")
            if len(old) != len(new) or at < 0:
                raise ValueError(f"battle at {p['at']}: old and new differ in length, or below {BATTLE_BASE:#x}")
            who = f"{lk.who} {lk.slot}"
            for o_at, o_old, o_new, o_who in out:
                lo, hi = max(at, o_at), min(at + len(new), o_at + len(o_new))
                if lo < hi and new[lo - at:hi - at] != o_new[lo - o_at:hi - o_at]:
                    raise ValueError(f"battle at {BATTLE_BASE + lo:#x}: {who} and {o_who} write different bytes")
            out.append((at, old, new, who))
    return out


def battle(disc, looks, base) -> list[str]:
    """Write every look's `battle` patches into `disc`'s BATTLE.X, each checked against `base`'s (FF7's) bytes;
    the module may already hold them (a build patched before)."""
    pts = battle_patches(looks)
    if not pts:
        return []
    ff7 = base.module(BATTLE_MODULE)
    now = disc.module(BATTLE_MODULE)
    notes = []
    for at, old, new, who in pts:
        if bytes(ff7[at:at + len(old)]) != old:
            raise ValueError(f"battle at {BATTLE_BASE + at:#x} ({who}): FF7 has {bytes(ff7[at:at + len(old)]).hex()}, "
                             f"the patch expects {old.hex()}")
        have = bytes(now[at:at + len(old)])
        if have not in (old, new):
            raise ValueError(f"battle at {BATTLE_BASE + at:#x} ({who}): the build has {have.hex()}, "
                             f"neither FF7's nor the patch")
        disc.patch_module(BATTLE_MODULE, at, new, f"Snap! battle code ({who})")
        notes.append(f"{BATTLE_BASE + at:#x}")
    return [f"BATTLE.X: battle code at {', '.join(notes)}"]


def camera_files(disc) -> list[str]:
    e = disc.iso.entries
    names = e.keys() if isinstance(e, dict) else [getattr(x, "path", x) for x in (e() if callable(e) else e)]
    return sorted(str(n) for n in names if re.search(r"/CAMDAT\d\.LZS$", str(n).upper()))


def script_at(data: bytes, table: int, cam: int, variant: int = 0) -> int:
    """File offset of camera `cam`'s script in table `table` of a CAMDAT file (decompressed)."""
    base = int.from_bytes(data[0:4], "little") & 0xFFFF0000
    t = int.from_bytes(data[4 * table:4 * table + 4], "little") - base
    return int.from_bytes(data[t + 4 * (3 * cam + variant):t + 4 * (3 * cam + variant) + 4], "little") - base


def edit_camera(data: bytes, edits: list[dict]) -> bytes:
    """A CAMDAT file (decompressed) with the waits changed, in every variant's script."""
    out = bytearray(data)
    for e in edits:
        if "alias" in e:
            # T407: point variant `variant`'s table entry at variant `alias`'s script (a variant's own script can be
            # too short for a rewrite; FF7's v1/v2 focus scripts of Omnislash's camera are 72 bytes)
            # T422: `alias_id` / `alias_script` take the script of another camera id / table (a free script's bytes,
            # rewritten by an offset edit), `skip` bytes into it (two scripts written back to back in one space)
            base = int.from_bytes(data[0:4], "little") & 0xFFFF0000
            t = int.from_bytes(data[4 * int(e["script"]):4 * int(e["script"]) + 4], "little") - base
            cam, v, a = int(e["id"]), int(e["variant"]), int(e["alias"])
            if v not in range(3) or a not in range(3):
                raise ValueError("camera variant must be 0, 1 or 2")
            entry = t + 4 * (3 * cam + v)
            target = script_at(data, int(e.get("alias_script", e["script"])), int(e.get("alias_id", cam)), a)
            out[entry:entry + 4] = (base + target + int(e.get("skip", 0))).to_bytes(4, "little")
            continue
        variants = [int(e["variant"])] if "variant" in e else range(3)
        if any(v not in range(3) for v in variants):
            raise ValueError("camera variant must be 0, 1 or 2")
        for v in variants:
            at = script_at(data, int(e["script"]), int(e["id"]), v)
            if "offset" in e:
                # Checked, fixed-size camera operand edits. Unlike scanning to
                # the first FF byte, this also handles signed coordinates.
                offset = int(e["offset"])
                old = _hexbytes(e["old"], "camera old")
                new = _hexbytes(e["new"], "camera new")
                if offset < 0 or not old or len(old) != len(new) or offset + len(old) > 512:
                    raise ValueError("camera operand patch must fit 512 bytes and preserve length")
                w = at + offset
                have = bytes(out[w:w + len(old)])
                if have not in (old, new):
                    raise ValueError(f"camera {e['id']:#x} script {e['script']} at {offset}: "
                                     f"has {have.hex()}, expected {old.hex()}")
                out[w:w + len(new)] = new
                continue
            waits = [m.start() + 1 for m in WAIT.finditer(data, at, at + 512)]
            end = data.find(b"\xFF", at)
            waits = [w for w in waits if end < 0 or w < end]
            n = int(e.get("wait", 0))
            if n >= len(waits):
                raise ValueError(f"camera {e['id']:#x} script {e['script']}: no wait {n} ({len(waits)} waits)")
            w = waits[n]
            if out[w] not in (int(e["old"]), int(e["new"])):
                raise ValueError(f"camera {e['id']:#x} script {e['script']} wait {n} is {out[w]}, expected {e['old']}")
            if not 0 < int(e["new"]) < 256:
                raise ValueError(f"camera wait {e['new']} must be 1-255")
            out[w] = int(e["new"])
    return bytes(out)


def edits_for_file(edits: list[dict], name: str, names: list[str]) -> list[dict]:
    """Select explicit formation files; never silently ignore a misspelled path."""
    for edit in edits:
        if "file" in edit and edit["file"] not in names:
            raise ValueError(f"camera file {edit['file']!r} is not on the disc")
    return [edit for edit in edits if "file" not in edit or edit["file"] == name]


def cameras(disc, looks, base, log=print) -> list[str]:
    """Write every look's `camera` edits into each CAMDAT file of `disc`, made from `base`'s bytes."""
    from . import lzss
    edits = [e for lk in looks for e in (lk.data.get("camera") or [])]
    if not edits:
        return []
    notes = []
    names = camera_files(base)
    for name in names:
        selected = edits_for_file(edits, name, names)
        if not selected:
            continue
        raw = base.read(name)
        new = edit_camera(lzss.decompress(raw), selected)
        # A Studio camera preview can still be opened on a historical game image.
        # Keep the data its installed renderer expects when replacing camera scripts.
        from .spellfx import LEGACY_BANK_OFFSET, LEGACY_BANK_TAG
        current = lzss.decompress(disc.read(name))
        if current[LEGACY_BANK_OFFSET:].startswith(LEGACY_BANK_TAG):
            new = new[:LEGACY_BANK_OFFSET].ljust(LEGACY_BANK_OFFSET, b"\0") + current[LEGACY_BANK_OFFSET:]
        packed = lzss.compress(new)
        if packed != disc.read(name):
            disc.replace(name, packed, "Snap! camera waits")
        notes.append(f"{name}: camera waits " + ", ".join(f"{e['id']:#x}/{e['script']}/" + (f"v{e['variant']}->v{e['alias']}" if 'alias' in e else (f"+{e['offset']}" if 'offset' in e else f"wait {e.get('wait', 0)}") + f"={e['new']}")
                                                          for e in selected))
    return notes


def check(lk, disc) -> list[str]:
    """What `effect`/`cameras` would refuse for one look on `disc` (the base disc), and a camera id that is not the
    Snap!'s alone (another limit record or an enemy attack names it; the KERNEL's copies of a limit, Tifa's reel
    hits, may)."""
    from . import lzss
    d = lk.data
    problems = [f"{k} must be a list" for k in ("code", "camera", "battle") if k in d and not isinstance(d[k], list)]
    if not problems and disc is not None and d.get("battle"):
        try:
            ff7 = disc.module(BATTLE_MODULE)
            for at, old, _, _ in battle_patches([lk]):
                if bytes(ff7[at:at + len(old)]) != old:
                    problems.append(f"battle at {BATTLE_BASE + at:#x}: FF7 has {bytes(ff7[at:at + len(old)]).hex()}, "
                                    f"the patch expects {old.hex()}")
        except (ValueError, KeyError) as e:
            problems.append(str(e))
    if problems or disc is None or not d.get("camera"):
        return problems
    users = camera_users(disc)
    borrowed = borrowed_cameras(d["camera"])
    for cam in sorted({int(e["id"]) for e in d["camera"]} - borrowed):
        others = [u for u in users.get(cam, []) if not u.startswith("kernel ")]
        if len(others) > 1 or any(not u.startswith("limit ") for u in others):
            problems.append(f"camera {cam:#x} is also used by {', '.join(others)}")
    for cam in sorted(borrowed):          # T438: a borrowed script's space must be named by nothing at all
        if users.get(cam):
            problems.append(f"camera {cam} (borrowed for its space) is used by {', '.join(users[cam])}")
    names = camera_files(disc)
    for name in names:
        try:
            selected = edits_for_file(d["camera"], name, names)
            data = lzss.decompress(disc.read(name))
            edit_camera(data, selected)
            problems += [f"{name}: {p}" for p in space_problems(data, selected, {int(e["id"]) for e in d["camera"]})]
        except (ValueError, IndexError, KeyError) as e:
            problems.append(f"{name}: {e}")
    return problems


def borrowed_cameras(edits: list[dict]) -> set[int]:
    """Camera ids whose script space a look takes for another camera's scripts (T422 `alias_id`), not its own."""
    return {int(e["alias_id"]) for e in edits if "alias_id" in e and int(e["alias_id"]) != int(e["id"])}


def script_owners(data: bytes) -> dict[int, set[int]]:
    """Script start (file offset) -> the camera ids whose table entries (either table, any variant) point there."""
    base = int.from_bytes(data[0:4], "little") & 0xFFFF0000
    n = (int.from_bytes(data[4:8], "little") - int.from_bytes(data[0:4], "little")) // 12
    out: dict[int, set[int]] = {}
    for table in (0, 1):
        for cam in range(n):
            for v in range(3):
                at = script_at(data, table, cam, v)
                if 0 <= at < len(data):
                    out.setdefault(at, set()).add(cam)
    return out


def space_problems(data: bytes, edits: list[dict], allowed: set[int]) -> list[str]:
    """T438: every byte an `offset` edit writes lies in script cells (from one table-referenced script start to the
    next) whose every pointing camera id is in `allowed` (the look's own cameras and the ones it borrows). Scripts
    share bytes between variants and ids, so a write into one id's space can change another id's shot."""
    owners = script_owners(data)
    starts = sorted(owners)
    import bisect
    out = []
    for e in edits:
        if "offset" not in e:
            continue
        at = script_at(data, int(e["script"]), int(e["id"]), int(e.get("variant", 0))) + int(e["offset"])
        n = len(_hexbytes(e["new"], "camera new"))
        first = bisect.bisect_right(starts, at) - 1
        cells = [s for s in starts[max(first, 0):] if s < at + n]
        hit = sorted(set().union(*(owners[s] for s in cells)) - allowed) if cells else []
        if hit:
            out.append(f"camera {int(e['id'])} script {e['script']} +{e['offset']} ({n} bytes at {at:#x}) "
                       f"also changes camera{'s' if len(hit) > 1 else ''} {', '.join(map(str, hit))}")
    return out


def camera_users(disc) -> dict[int, list[str]]:
    """Camera id -> what names it: limit records, KERNEL attacks (single or multi), KERNEL commands (+4/+6) and items
    (+8), enemy attacks, and the per-attack camera overrides of each SCENE.BIN enemy record (+0x68, 16 u16 beside
    the attack ids at +0x48; T438: battle 924's Safer calls camera 392 for Super Nova this way, its attack record
    naming none). Not seen: an effect file's code asking for a camera by id."""
    from . import battle, limits
    from .kernel import Kernel
    out: dict[int, list[str]] = {}

    def add(rec: bytes, who: str) -> None:
        for o in (8, 10):
            out.setdefault(int.from_bytes(rec[o:o + 2], "little"), []).append(who)
    t = disc.read(limits.LIMIT_FILE)
    for i in range(128):
        rec = t[0x1324 + 28 * i:0x1324 + 28 * i + 28]
        if rec != b"\xff" * 28:
            add(rec, f"limit {0x80 + i:#x}")
    s = Kernel(disc.read("INIT/KERNEL.BIN")).sections[1].raw
    for i in range(len(s) // 28):
        add(s[28 * i:28 * i + 28], f"kernel {i:#x}")
    for sc in battle.scenes(disc.read("BATTLE/SCENE.BIN")):
        for slot in range(32):
            aid = int.from_bytes(sc.raw[battle.ATTACK_IDS + 2 * slot:battle.ATTACK_IDS + 2 * slot + 2], "little")
            if aid != 0xFFFF:
                add(sc.raw[0x4C0 + 28 * slot:0x4C0 + 28 * slot + 28], f"enemy attack {aid:#x}")
        for i, eid in enumerate(sc.enemy_ids()):
            if eid == 0xFFFF:
                continue
            rec = sc.raw[battle.ENEMY_NAMES + battle.ENEMY_RECORD * i:battle.ENEMY_NAMES + battle.ENEMY_RECORD * (i + 1)]
            for k in range(16):
                aid, cam = (int.from_bytes(rec[o + 2 * k:o + 2 * k + 2], "little") for o in (0x48, 0x68))
                if cam != 0xFFFF:
                    out.setdefault(cam, []).append(f"enemy camera override (scene {sc.index}, attack {aid:#x})")
    kernel = Kernel(disc.read("INIT/KERNEL.BIN"))
    cmd, items = kernel.sections[0].raw, kernel.sections[4].raw
    for i in range(len(cmd) // 8):
        for o in (4, 6):
            out.setdefault(int.from_bytes(cmd[8 * i + o:8 * i + o + 2], "little"), []).append(f"command {i:#x}")
    for i in range(len(items) // 28):
        out.setdefault(int.from_bytes(items[28 * i + 8:28 * i + 10], "little"), []).append(f"item {i:#x}")
    out.pop(0xFFFF, None)
    return {k: sorted(set(v)) for k, v in out.items()}
