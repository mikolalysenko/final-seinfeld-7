"""Cycle-accurate Beetle PSX (Mednafen) real-hardware accuracy test suite (T658).

Runs a built disc image through Beetle PSX with strict hardware settings (pure R3000A interpreter,
4 KiB I-cache, exact load-delay slots, native 2x CD-ROM speed, 100% CPU, 1x GPU, no GTE overclock,
authentic Sony US BIOS ``scph5501.bin``):

* ``bios``     — Cold power-on -> title -> New Game -> opening FMV -> MD1STIN across multiple BIOSes
                 (``scph5501.bin``, ``psxonpsp660.bin``, and PCSX-Redux ``openbios``).
* ``reverb``   — Warps into AKAO ``reverb=4`` maps (``MDS7ST1`` song 10 and World Map song 14) with
                 ``MULCK=0``, verifying ``AKAO_set_reverb`` clamps mode 4 -> 3 (STUDIO_B, 0x7B7C0) on
                 Beetle PSX and verifying **0 corrupted bytes** in SPU RAM ``0x77100..0x7B7AF`` via
                 PCSX ReARMed save-state SPU RAM dump.
* ``snaps``    — Runs all 7 Snap!s whose prop code was fixed in T658 (Air Bud 1-1/1-2/3-2/4-1,
                 Susan 2-2/3-1/4-1) plus the heaviest custom-MIPS Snaps (Jerry 1-1/4-1, George
                 1-2/2-1/3-2/4-1, Elaine 3-1/3-2/4-1, Kramer 3-1/4-1, Peterman 2-1, Frank 3-1) on
                 Beetle PSX with ``PacketUsage`` GPU buffer monitoring.
* ``spells``   — Casts all 3 custom-MIPS spell gags (Cold 1 / BRIZAD, Zap 1 / THUNDER, Stink 1 / BIO)
                 on Beetle PSX with ``PacketUsage`` monitoring.
* ``stress``   — Heavy 3-member custom-model boss fights (battle 324 Guard Scorpion: Jerry Ultima +
                 George + Elaine, and Air Bud + Kramer + Peterman) on Beetle PSX, monitoring GPU
                 polygon buffer peak usage and winning cleanly back to the field.
* ``cdstream`` — Forces mid-file libcd read-error retries (``REMAIN = -1``) during map and battle
                 loads on Beetle PSX, verifying ``cdstream`` recovers cleanly with identical map data.

Usage::

    uv run python -m fs7.emu.hwtest out/<branch>/final-seinfeld-7-disc1.cue
    uv run python -m fs7.emu.hwtest out/<branch>/final-seinfeld-7-disc1.cue --groups bios,reverb,spells,stress
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

from .. import config, disc, spu
from . import battle as B, flags as FL, names as N, ram as R, savemap as SM, world as WM
from .boot import Machine

BEETLE_CORE_NAME = "mednafen_psx_libretro.dylib"

STRICT_BEETLE_OPTIONS = {
    "beetle_psx_cpu_dynarec": "disabled",          # cycle-accurate Mednafen R3000A interpreter (load delays + I-cache)
    "beetle_psx_cd_fastload": "2x(native)",        # authentic PS1 2x CD-ROM timing
    "beetle_psx_cpu_freq_scale": "100%",           # authentic 33.8688 MHz
    "beetle_psx_gpu_overclock": "1x(native)",      # authentic GPU fillrate
    "beetle_psx_gte_overclock": "disabled",
    "beetle_psx_spu_silent_voice": "disabled",     # full hardware SPU accuracy
    "beetle_psx_skip_bios": "disabled",            # full BIOS boot
    "beetle_psx_region": "ntsc-u",
    "beetle_psx_override_bios": "disabled",        # authentic scph5501.bin
}

# All 7 Snap!s fixed in T658 (Air Bud + Susan) plus heaviest custom-MIPS Snaps across the cast
SNAP_SUITE: tuple[tuple[str, str, int], ...] = (
    # Fixed R3000A load-delay Snap!s (T658)
    ("red_xiii", "1-1", 300),     # Air Bud: Fast Break (SLDFANG)
    ("red_xiii", "1-2", 300),     # Air Bud: Two-Minute Drill (LUNATIC)
    ("red_xiii", "3-2", 300),     # Air Bud: Grand Slam (ERAVE)
    ("red_xiii", "4-1", 300),     # Air Bud: Air Buddies (COSMO)
    ("aeris", "2-2", 300),        # Susan: The Doll (BRAND)
    ("aeris", "3-1", 300),        # Susan: Bubble Boy (S_GUARD)
    ("aeris", "4-1", 300),        # Susan: The Foundation (GOSPEL)
    # Heaviest custom-MIPS Snaps across the rest of the cast
    ("cloud", "1-1", 300),        # Jerry: Mic Drop (BLAVER two-hit wrapper)
    ("cloud", "4-1", 300),        # Jerry: Headliner (BUSHIN2 brick wall + spotlight + bursts)
    ("barret", "1-2", 300),       # George: Toupee (M_BREAK custom camera + prop)
    ("barret", "2-1", 300),       # George: Trash Eclair (GRENADE bone props)
    ("barret", "2-2", 300),       # George: It's Not You (H_BLOW 0xb88 load-delay fix, T675)
    ("barret", "3-2", 300),       # George: Frogger (ANGERMAX frog props)
    ("barret", "4-1", 300),       # George: Do the Opposite (CATASTRO + BATTLE.X hooks)
    ("tifa", "3-1", 300),         # Elaine: Tops Only (TIFA reels + muffin prop)
    ("tifa", "3-2", 300),         # Elaine: Jujyfruits (TIFA reels + candy props + waits)
    ("tifa", "4-1", 300),         # Elaine: Get Out! (TIFA reels + shove stubs)
    ("yuffie", "3-1", 300),       # Kramer: Double Dip (BATTLE.X 0x800D2200/0x800D2300 hooks)
    ("yuffie", "4-1", 300),       # Kramer: The Entrance (FOE_POSE FLAT + door morph)
    ("cait_sith", "2-1", 300),    # Peterman: Catalogue (reels + outcomes)
    ("cid", "3-1", 300),          # Frank: Insanity Later (DIVE junk pile wrapper)
)

SPELL_GAGS: tuple[tuple[str, str, int], ...] = (
    ("Cold 1 (BRIZAD)", "Ice", 30),
    ("Zap 1 (THUNDER)", "Lightning", 33),
    ("Stink 1 (BIO)", "Poison", 39),
)


def beetle_core() -> Path:
    env = os.environ.get("FS7_BEETLE")
    candidates = [Path(env).expanduser()] if env else []
    candidates += [config.LOCAL / "cores" / BEETLE_CORE_NAME, config.ROOT / "build" / "cores" / BEETLE_CORE_NAME]
    found = next((p for p in candidates if p.exists()), None)
    if found is None:
        raise FileNotFoundError("no Beetle PSX core: run `make beetle-core` first")
    return found


def _prepare_md1(m: Machine, image: Path) -> bytes:
    """Boot or load cached Beetle PSX MD1_1 field state (accurate drive, music unlocked)."""
    from .. import scenario as S

    S.CACHE = config.OUT / f"scenario-cache-{Path(m.core.path).stem}"
    S.reach_start(m, image, {"from": "opening", "warp": "MD1_1"}, log=lambda *_: None)
    m.poke(FL.MUSIC_LOCK, b"\x00")
    m.run(60)
    return m.save_state()


def _run_bios_one(image: Path, bios_mode: str) -> dict:
    """Cold boot on Beetle PSX under one BIOS override ('disabled'=scph5501, 'psxonpsp', 'openbios')."""
    opts = {**STRICT_BEETLE_OPTIONS, "beetle_psx_override_bios": bios_mode}
    t0 = time.time()
    with Machine(image, core=beetle_core(), options=opts) as m:
        ram = m.core.save_ram()
        ram[:] = bytearray(len(ram))
        m.run_until(lambda: m.brightness() >= 50, 6000, what=f"{bios_mode} title picture")
        title_f = m.frames
        m.new_game(limit=8000)
        m.run_until(lambda: m.u16(0x8006E114) > 0, 4000, what=f"{bios_mode} opening FMV")
        movie_start = m.frames
        m.run(180)
        mf = m.u16(0x8006E114)
        if mf < 10:
            raise AssertionError(f"{bios_mode}: opening movie counter stuck at {mf}")
        m.wait_field(116, 15000)
        return {
            "bios": bios_mode,
            "ok": True,
            "title_frame": title_f,
            "movie_start_frame": movie_start,
            "movie_counter_after_3s": mf,
            "md1stin_frame": m.frames,
            "wall_s": round(time.time() - t0, 1),
        }


def run_bios(image: Path, log=print) -> dict:
    """Test cold boot across scph5501.bin, psxonpsp660.bin (when present), and openbios in isolated workers."""
    modes = ["disabled"]
    if (config.BIOS / "psxonpsp660.bin").exists() or (config.BIOS / "PSXONPSP660.bin").exists():
        modes.append("psxonpsp")
    modes.append("openbios")
    results = {}
    for mode in modes:
        proc = subprocess.run(
            [sys.executable, "-m", "fs7.emu.hwtest", str(image), "--worker-bios", mode],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0:
            results[mode] = {"bios": mode, "ok": False, "error": (proc.stderr or proc.stdout).strip()[-400:]}
        else:
            line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON:")][-1]
            results[mode] = json.loads(line.removeprefix("RESULT_JSON:"))
        log(f"hwtest bios[{mode}]: {results[mode]}")
    return results


def _run_reverb_pcsx_spu_bytes(image: Path) -> dict:
    """Exact 512 KiB SPU RAM byte verification across reverb=4 maps (MDS7ST1 + World Map) on PCSX ReARMed."""
    from .. import scenario as S
    from ..scenario import warp_entry

    d = disc.Disc.open(image.with_suffix(".bin"))
    spu_addr, instr_data = spu.bank(d.read("SOUND/INSTR.ALL"))
    d.close()
    want_start = 0x77100
    want_slice = instr_data[want_start - spu_addr:]

    def find_spu_ram(state: bytes) -> int:
        needle = instr_data[:4096]
        idx = state.find(needle)
        if idx <= 0 or state.find(needle, idx + 1) >= 0:
            raise RuntimeError("SPU RAM bank signature not uniquely found in save state")
        return idx - spu_addr

    out: dict = {"spu_range": f"{want_start:#x}..{want_start + len(want_slice):#x}", "checks": {}}
    with Machine(image) as m:
        S.reach_start(m, image, {"from": "opening", "warp": "MD1_1"}, log=lambda *_: None)
        m.poke(FL.MUSIC_LOCK, b"\x00")
        m.run(30)
        st0 = m.save_state()
        spu_off = find_spu_ram(st0)

        # MDS7ST1 (song 10 = Anxious Heart, AKAO reverb=4)
        m.warp(*warp_entry("MDS7ST1"), limit=1200)
        m.run(240)
        st1 = m.save_state()
        got1 = st1[spu_off + want_start:spu_off + want_start + len(want_slice)]
        diff1 = sum(a != b for a, b in zip(got1, want_slice))
        out["checks"]["MDS7ST1"] = {
            "song": m.u16(0x8009A14E),
            "rev_mode": m.u32(0x8009A140),
            "attr_mode": m.u32(0x8009C568) & 0xFF,
            "corrupted_bytes": diff1,
        }

        # World Map (song 14 = Main Theme of FF7, AKAO reverb=4)
        for a, b in R.jump_request(1, 0, 0, 0, 0):
            m.poke(a, b)
        m.run_until(lambda: WM.on_map(m), 3000, what="world map")
        m.run(240)
        st2 = m.save_state()
        got2 = st2[spu_off + want_start:spu_off + want_start + len(want_slice)]
        diff2 = sum(a != b for a, b in zip(got2, want_slice))
        out["checks"]["WORLD"] = {
            "song": m.u16(0x8009A14E),
            "rev_mode": m.u32(0x8009A140),
            "attr_mode": m.u32(0x8009C568) & 0xFF,
            "corrupted_bytes": diff2,
        }
    out["ok"] = all(
        c["corrupted_bytes"] == 0 and c["rev_mode"] == 3 and c["attr_mode"] == 3
        for c in out["checks"].values()
    ) and out["checks"]["MDS7ST1"]["song"] == 10 and out["checks"]["WORLD"]["song"] == 14
    return out


def _run_beetle_suite(image: Path, groups: set[str], log=print) -> dict:
    """Run reverb / snaps / spells / stress / cdstream inside one Beetle PSX session."""
    from .. import snaprec
    from ..scenario import warp_entry

    names = N.load(str(image))
    res: dict = {}
    with Machine(image, core=beetle_core(), options=STRICT_BEETLE_OPTIONS) as m:
        base = _prepare_md1(m, image)

        if "reverb" in groups:
            m.load_state(base)
            m.warp(*warp_entry("MDS7ST1"), limit=1800)
            m.run(240)
            mds_song = m.u16(0x8009A14E)
            mds_rev = m.u32(0x8009A140)
            mds_attr = m.u32(0x8009C568) & 0xFF
            for a, b in R.jump_request(1, 0, 0, 0, 0):
                m.poke(a, b)
            m.run_until(lambda: WM.on_map(m), 4000, what="Beetle world map")
            m.run(240)
            wm_song = m.u16(0x8009A14E)
            wm_rev = m.u32(0x8009A140)
            wm_attr = m.u32(0x8009C568) & 0xFF
            res["reverb_beetle"] = {
                "MDS7ST1": {"song": mds_song, "rev_mode": mds_rev, "attr_mode": mds_attr},
                "WORLD": {"song": wm_song, "rev_mode": wm_rev, "attr_mode": wm_attr},
                "ok": (mds_song == 10 and mds_rev == 3 and mds_attr == 3
                       and wm_song == 14 and wm_rev == 3 and wm_attr == 3),
            }
            log(f"hwtest reverb_beetle: {res['reverb_beetle']}")

        if "snaps" in groups:
            snaps_out = {}
            for who, slot, bid in SNAP_SUITE:
                key = f"{who}:{slot}"
                t0 = time.time()
                try:
                    m.hooks.clear()
                    m.load_state(base)
                    char = snaprec.CHAR[who]
                    allies = snaprec.OUTCOME_ALLIES if (who == "cait_sith" and slot == "2-1") else ()
                    snaprec.setup(m, char, slot, allies=allies)
                    b = B.Battle(m).start(bid)
                    b.freeze_enemies()
                    for k in sorted(b.enemies()):
                        m.poke(B.actor_addr(k) + B.A_HP, struct.pack("<II", snaprec.TOUGH, snaprec.TOUGH))
                    m.run(120)
                    b.wait_turn(0)
                    _level, n = (int(x) for x in slot.split("-"))
                    if who == "tifa":
                        b.limit(0)
                    elif who == "cait_sith" and slot == "2-1":
                        b._command(0, "limit")
                        m.tap("circle", 4, 2)
                        m.run_until(lambda: m.u16(B.MENU) == 0x1A, 180, what="Peterman reels")
                        for _ in range(8):
                            for f in range(44):
                                m.run(1, "circle" if 28 <= f < 32 else None)
                                if m.u16(B.MENU) != 0x1A:
                                    break
                            if m.u16(B.MENU) != 0x1A:
                                break
                        if m.u16(B.MENU) == 0x1A:
                            raise RuntimeError("Peterman reels did not finish")
                        for at in snaprec.REEL_SYMBOLS:
                            m.poke(at, bytes(snaprec.OUTCOMES["toy-box"]))
                        b.wait_action(0, limit=snaprec.MOST)
                    else:
                        rec = m.read(SM.CACHE + snaprec.CACHE_RECORDS + 28 * (n - 1), 28)
                        target = 4 if (rec[0x0C] & 0x02) else None
                        b.limit(n - 1, target=target)
                    m.run_until(lambda: m.u16(snaprec.EFFECT_THREADS) < 2, 300, what=f"{key} effect threads")
                    m.run(30)
                    pk = b.packets.as_dict()
                    peak = max(pk["peak_bytes"], default=0)
                    snaps_out[key] = {
                        "ok": peak <= pk["capacity"],
                        "peak_bytes": peak,
                        "capacity": pk["capacity"],
                        "wall_s": round(time.time() - t0, 1),
                    }
                except Exception as ex:  # noqa: BLE001
                    snaps_out[key] = {"ok": False, "error": str(ex)[:200], "wall_s": round(time.time() - t0, 1)}
                finally:
                    m.hooks.clear()
                log(f"hwtest snap[{key}]: {snaps_out[key]}")
            res["snaps"] = snaps_out

        if "spells" in groups:
            spells_out = {}
            for label, mat_name, spell_id in SPELL_GAGS:
                t0 = time.time()
                try:
                    m.hooks.clear()
                    m.load_state(base)
                    SM.apply(m, SM.Setup.parse({
                        "party": ["cloud"],
                        "cloud": {"hp": 999, "mp": 999, "materia": [mat_name]},
                    }, names))
                    b = B.Battle(m).start(300)
                    b.freeze_enemies()
                    for k in sorted(b.enemies()):
                        m.poke(B.actor_addr(k) + B.A_HP, struct.pack("<II", 10000, 10000))
                    m.run(60)
                    b.wait_turn(0)
                    b.magic(spell_id, target=4)
                    m.run_until(lambda: m.u16(snaprec.EFFECT_THREADS) < 2, 300, what=f"{label} effect threads")
                    m.run(30)
                    pk = b.packets.as_dict()
                    peak = max(pk["peak_bytes"], default=0)
                    spells_out[label] = {
                        "ok": peak <= pk["capacity"],
                        "peak_bytes": peak,
                        "capacity": pk["capacity"],
                        "wall_s": round(time.time() - t0, 1),
                    }
                except Exception as ex:  # noqa: BLE001
                    spells_out[label] = {"ok": False, "error": str(ex)[:200], "wall_s": round(time.time() - t0, 1)}
                finally:
                    m.hooks.clear()
                log(f"hwtest spell[{label}]: {spells_out[label]}")
            res["spells"] = spells_out

        if "stress" in groups:
            stress_out = {}
            setups = [
                ("jerry_ultima_trio", {
                    "party": ["cloud", "barret", "tifa"],
                    "cloud": {"hp": 9999, "mp": 999, "weapon": "Ultima Weapon"},
                    "barret": {"hp": 9999, "mp": 999},
                    "tifa": {"hp": 9999, "mp": 999},
                }),
                ("airbud_kramer_peterman", {
                    "party": ["red_xiii", "yuffie", "cait_sith"],
                    "red_xiii": {"hp": 9999, "mp": 999},
                    "yuffie": {"hp": 9999, "mp": 999},
                    "cait_sith": {"hp": 9999, "mp": 999},
                }),
            ]
            for name, cfg in setups:
                t0 = time.time()
                try:
                    m.hooks.clear()
                    m.load_state(base)
                    SM.apply(m, SM.Setup.parse(cfg, names))
                    b = B.Battle(m).start(324)
                    b.freeze_enemies()
                    b.wait_turn(0)
                    b.attack(target=4)
                    pk = b.packets.as_dict()
                    peak = max(pk["peak_bytes"], default=0)
                    b.finish()
                    stress_out[name] = {
                        "ok": peak <= pk["capacity"],
                        "peak_bytes": peak,
                        "capacity": pk["capacity"],
                        "wall_s": round(time.time() - t0, 1),
                    }
                except Exception as ex:  # noqa: BLE001
                    stress_out[name] = {"ok": False, "error": str(ex)[:200], "wall_s": round(time.time() - t0, 1)}
                finally:
                    m.hooks.clear()
                log(f"hwtest stress[{name}]: {stress_out[name]}")
            res["stress"] = stress_out

        if "field" in groups:
            # Verify FIELD.BIN's four per-vertex scratchpad workspace patches are live in RAM
            # on Beetle PSX (preventing DuckStation/Beetle spikes and real-PS1 0x1F800400 DBE crashes).
            from ..fieldmodel import mod as fm_mod
            t0 = time.time()
            try:
                m.load_state(base)
                m.run(30)
                ws_ok = {}
                for name, _stride, words in fm_mod.FIELD_SCRATCHPAD_PATCHES:
                    ws_ok[name] = all(m.u32(0x800A0000 + at) == new for at, _old, new in words)
                # Warp across heavy >126-vert-part maps (MD1_1 Jerry+George, MDS7PB_1 Elaine, GAIA_2 KAWAI)
                visited = {}
                for map_name in ("MD1_1", "MDS7PB_1", "GAIA_2"):
                    m.load_state(base)
                    m.warp(*warp_entry(map_name), limit=2400)
                    m.run(60)
                    visited[map_name] = {"field_id": m.field_id(), "brightness": round(m.brightness(), 1)}
                res["field"] = {
                    "ok": all(ws_ok.values()) and all(v["brightness"] > 5.0 for v in visited.values()),
                    "workspaces": ws_ok,
                    "maps": visited,
                    "wall_s": round(time.time() - t0, 1),
                }
            except Exception as ex:  # noqa: BLE001
                res["field"] = {"ok": False, "error": str(ex)[:200], "wall_s": round(time.time() - t0, 1)}
            log(f"hwtest field: {res['field']}")

        if "cdstream" in groups:
            # Verify cdstream recovers cleanly from mid-file libcd read errors (REMAIN = -1) on Beetle PSX
            t0 = time.time()
            try:
                entry = warp_entry("MKT_W")
                # Clean reference load
                m.load_state(base)
                m.warp(*entry, limit=1800)
                clean_hash = hashlib.sha1(m.read(R.FIELD_DAT, 77776)).hexdigest()[:16]

                # Fault-injected load: force libcd read error (REMAIN = -1 at 0x80051A34) twice during transfer
                m.load_state(base)
                injected = [0]

                def inject_cd_err(mach):
                    if injected[0] < 2 and mach.u32(0x80071A60) == 0xE and mach.u32(0x80051A34) > 2:
                        mach.poke(0x80051A34, (-1).to_bytes(4, "little", signed=True))
                        injected[0] += 1

                m.hooks.append(inject_cd_err)
                m.warp(*entry, limit=2400)
                m.hooks.clear()
                retry_hash = hashlib.sha1(m.read(R.FIELD_DAT, 77776)).hexdigest()[:16]
                res["cdstream"] = {
                    "ok": injected[0] == 2 and retry_hash == clean_hash,
                    "injected_errors": injected[0],
                    "clean_hash": clean_hash,
                    "retry_hash": retry_hash,
                    "wall_s": round(time.time() - t0, 1),
                }
            except Exception as ex:  # noqa: BLE001
                m.hooks.clear()
                res["cdstream"] = {"ok": False, "error": str(ex)[:200]}
            log(f"hwtest cdstream: {res['cdstream']}")

    return res


def run_all(image: Path, groups: list[str], out_dir: Path | None = None, log=print) -> dict:
    wanted = set(groups)
    report: dict = {"image": str(image), "groups": groups, "results": {}}
    if "bios" in wanted:
        report["results"]["bios"] = run_bios(image, log=log)
    if "reverb" in wanted:
        # Run PCSX ReARMed exact SPU RAM check in a subprocess so Beetle core never collides with PCSX core
        proc = subprocess.run(
            [sys.executable, "-m", "fs7.emu.hwtest", str(image), "--worker-reverb-spu"],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            report["results"]["reverb_spu_ram"] = {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-400:]}
        else:
            line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON:")][-1]
            report["results"]["reverb_spu_ram"] = json.loads(line.removeprefix("RESULT_JSON:"))
        log(f"hwtest reverb_spu_ram: {report['results']['reverb_spu_ram']}")
    beetle_groups = wanted & {"reverb", "field", "snaps", "spells", "stress", "cdstream"}
    if beetle_groups:
        report["results"].update(_run_beetle_suite(image, beetle_groups, log=log))
    failures = collect_failures(report)
    report["ok"] = not failures
    report["failures"] = failures
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "hwtest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def collect_failures(report: dict) -> list[str]:
    bad: list[str] = []
    for grp, val in report.get("results", {}).items():
        if isinstance(val, dict) and "ok" in val:
            if not val["ok"]:
                bad.append(f"{grp}: {val.get('error', val)}")
        elif isinstance(val, dict):
            for k, sub in val.items():
                if isinstance(sub, dict) and not sub.get("ok", True):
                    bad.append(f"{grp}[{k}]: {sub.get('error', sub)}")
    return bad


def main(argv: list[str] | None = None) -> int:
    from ..scenario import default_image

    ap = argparse.ArgumentParser(prog="python -m fs7.emu.hwtest", description=__doc__.split("\n\n")[0])
    ap.add_argument("image", type=Path, nargs="?", help="disc 1 .cue (default: this branch's build)")
    ap.add_argument("--groups", default="bios,reverb,field,snaps,spells,stress,cdstream")
    ap.add_argument("--out", type=Path, help="directory for hwtest.json")
    ap.add_argument("--worker-bios", help=argparse.SUPPRESS)
    ap.add_argument("--worker-reverb-spu", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    image = args.image or default_image()

    if args.worker_bios:
        print("RESULT_JSON:" + json.dumps(_run_bios_one(image, args.worker_bios)))
        return 0
    if args.worker_reverb_spu:
        print("RESULT_JSON:" + json.dumps(_run_reverb_pcsx_spu_bytes(image)))
        return 0

    out_dir = args.out or (default_image().parent / "hwtest")
    rep = run_all(image, [g.strip() for g in args.groups.split(",") if g.strip()], out_dir=out_dir)
    if rep["failures"]:
        print(f"hwtest FAILED ({len(rep['failures'])} failure(s)):")
        for f in rep["failures"]:
            print(f"  - {f}")
        return 1
    print(f"hwtest PASSED -> {out_dir / 'hwtest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
