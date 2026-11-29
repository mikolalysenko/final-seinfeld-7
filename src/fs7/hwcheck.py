"""PS1 real-hardware static and disc-image compliance checks (T658).

Catches real R3000A / SPU / CD-ROM / MDEC hardware bugs without needing a physical console:

* **R3000A MIPS I binary audit** (`check_mips_bytes`, `check_code_patches`): scans every custom MIPS routine
  shipped by the mod (`cdstream`, `soundtrack` reverb clamp, `battlecode`, `spellgags`, and every `code`,
  `battle`, `scratch`, and `outcomes` subroutine in `mod/limits/*/*.json`) for:
  - R3000A load-delay-slot violations (`lb/lh/lwl/lw/lbu/lhu/lwr/mfc0/cfc0/mfc2/cfc2` read by the very next
    instruction, including loads sitting in a branch delay slot whose target immediately reads that register),
  - R3000A HI/LO reverse hazards (`mfhi`/`mflo` followed within 2 instructions by `mult`/`div`/`mthi`/`mtlo`),
  - branch or jump instructions inside a branch/jump delay slot,
  - non-MIPS-I / invalid opcodes,
  - unaligned stack-pointer (`sp`) memory accesses or adjustments.
* **SPU RAM budget audit** (`check_spu_budget`): verifies all custom Seinfeld samples, comedy laugh track,
  and spell-gag ADPCM fit strictly below `soundtrack.BANK_LIMIT` (`0x7B7C0`, STUDIO_B reverb start).
* **Physical CD-ROM & MDEC disc audit** (`check_disc`): verifies Mode 2 raw sector sync, monotonic BCD MSF,
  mode byte, duplicate subheader match, Form 1 EDC + Reed-Solomon P/Q ECC, Form 2 XA EDC, ISO 9660 PVD
  `volume_space_size`, 74-minute (`333,000`) / 80-minute (`360,000`) CD-R limits, boot-exe/BATTLE.X hardware
  patches (`cdstream`, `BATTLE.X` TIM flush, SPU reverb clamp), SPU `INSTR.ALL` end address, and MDEC
  bitstream compliance on changed movies.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Callable

from . import battlecode as bc, cdrom, cdstream, config, disc, mdec, movie, soundtrack as st, spu

CDR_74MIN_SECTORS = 333_000     # 74:00:00 (safe across all vintage SCPH-1001/5501 CD-R lasers)
CDR_80MIN_SECTORS = 360_000     # 80:00:00 (standard 80-min CD-R / ODE ceiling)

_REGS = (
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3",
    "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7",
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
    "t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra",
)
_LOAD_OPS = {0x20: "lb", 0x21: "lh", 0x22: "lwl", 0x23: "lw", 0x24: "lbu", 0x25: "lhu", 0x26: "lwr"}
_STORE_OPS = {0x28: "sb", 0x29: "sh", 0x2A: "swl", 0x2B: "sw", 0x2E: "swr"}
_HILO_WR = {0x11: "mthi", 0x13: "mtlo", 0x18: "mult", 0x19: "multu", 0x1A: "div", 0x1B: "divu"}
_ALU_R = {
    0x04: "sllv", 0x06: "srlv", 0x07: "srav",
    0x20: "add", 0x21: "addu", 0x22: "sub", 0x23: "subu",
    0x24: "and", 0x25: "or", 0x26: "xor", 0x27: "nor",
    0x2A: "slt", 0x2B: "sltu",
}
_ALU_I = {0x08: "addi", 0x09: "addiu", 0x0A: "slti", 0x0B: "sltiu", 0x0C: "andi", 0x0D: "ori", 0x0E: "xori"}


def decode_word(w: int) -> tuple[str, set[int], int | None, bool, bool, bool, bool]:
    """Decode one 32-bit R3000A (MIPS I) instruction word.

    Returns ``(mnemonic, read_regs, load_dst, is_branch, is_mf_hilo, is_hilo_write, is_invalid)``.
    """
    if w == 0:
        return ("nop", set(), None, False, False, False, False)
    op = (w >> 26) & 0x3F
    rs = (w >> 21) & 0x1F
    rt = (w >> 16) & 0x1F
    fn = w & 0x3F
    reads: set[int] = set()
    load_dst: int | None = None
    is_branch = False
    is_mf = False
    is_hilo_wr = False
    is_invalid = False
    name = f"op{op:#x}"

    if op == 0:
        if fn in (0, 2, 3):
            reads = {rt}
            name = {0: "sll", 2: "srl", 3: "sra"}[fn]
        elif fn in _ALU_R:
            reads = {rs, rt}
            name = _ALU_R[fn]
        elif fn in (8, 9):
            reads = {rs}
            is_branch = True
            name = "jr" if fn == 8 else "jalr"
        elif fn in (0x10, 0x12):
            is_mf = True
            name = "mfhi" if fn == 0x10 else "mflo"
        elif fn in _HILO_WR:
            reads = {rs, rt} if fn >= 0x18 else {rs}
            is_hilo_wr = True
            name = _HILO_WR[fn]
        elif fn in (0x0C, 0x0D):
            name = "syscall" if fn == 0x0C else "break"
        else:
            is_invalid = True
    elif op == 1:
        reads = {rs}
        is_branch = True
        name = {0: "bltz", 1: "bgez", 0x10: "bltzal", 0x11: "bgezal"}.get(rt, f"regimm{rt:#x}")
        if rt not in (0, 1, 0x10, 0x11):
            is_invalid = True
    elif op in (2, 3):
        is_branch = True
        name = "j" if op == 2 else "jal"
    elif op in (4, 5):
        reads = {rs, rt}
        is_branch = True
        name = "beq" if op == 4 else "bne"
    elif op in (6, 7):
        reads = {rs}
        is_branch = True
        name = "blez" if op == 6 else "bgtz"
    elif op in _ALU_I:
        reads = {rs}
        name = _ALU_I[op]
    elif op == 0x0F:
        name = "lui"
    elif op in (0x10, 0x12):
        # COP0 / COP2 (GTE): mfc/cfc have a 1-instruction load delay on R3000A.
        name = f"cop{op - 0x10}"
        if rs in (0, 2):
            load_dst = rt
        elif rs in (4, 6):
            reads = {rt}
    elif op in _LOAD_OPS:
        reads = {rs}
        load_dst = rt
        name = _LOAD_OPS[op]
    elif op in _STORE_OPS:
        reads = {rs, rt}
        name = _STORE_OPS[op]
    elif op in (0x32, 0x3A):
        reads = {rs}
        name = "lwc2" if op == 0x32 else "swc2"
    else:
        is_invalid = True

    reads.discard(0)
    if load_dst == 0:
        load_dst = None
    return (name, reads, load_dst, is_branch, is_mf, is_hilo_wr, is_invalid)


def check_mips_words(label: str, base: int, words: tuple[int, ...] | list[int],
                     *, allow_invalid: bool = False) -> list[str]:
    """Audit R3000A instruction words for real-hardware hazards and alignment errors."""
    issues: list[str] = []
    n = len(words)
    for i, w in enumerate(words):
        name, _reads, load_dst, is_branch, is_mf, _is_hw, is_invalid = decode_word(w)
        addr = base + i * 4
        if is_invalid:
            if not allow_invalid:
                issues.append(f"{label} +{i * 4:#x} ({addr:#x}): invalid R3000A opcode {w:#010x}")
            continue

        # Check sp-relative alignment (sp is always 4-byte aligned on PS1 ABI)
        op = (w >> 26) & 0x3F
        rs = (w >> 21) & 0x1F
        rt = (w >> 16) & 0x1F
        imm = w & 0xFFFF
        simm = imm - 0x10000 if imm & 0x8000 else imm
        if rs == 29:
            if op in (0x23, 0x2B) and (simm & 3):
                issues.append(f"{label} +{i * 4:#x} ({addr:#x}): unaligned sp word access {name} {simm:#x}(sp)")
            elif op in (0x21, 0x25, 0x29) and (simm & 1):
                issues.append(f"{label} +{i * 4:#x} ({addr:#x}): unaligned sp halfword access {name} {simm:#x}(sp)")
            elif op == 9 and rt == 29 and (simm & 3):
                issues.append(f"{label} +{i * 4:#x} ({addr:#x}): unaligned stack adjust addiu sp, sp, {simm}")

        if i + 1 < n:
            n2, rd2, ldst2, br2, _mf2, _hw2, bad2 = decode_word(words[i + 1])
            if not bad2:
                if load_dst is not None and load_dst in rd2:
                    issues.append(
                        f"{label} +{i * 4:#x} ({addr:#x}): R3000A load-delay hazard: "
                        f"{name} ${_REGS[load_dst]} followed immediately by {n2} reading ${_REGS[load_dst]}"
                    )
                if is_branch and br2:
                    issues.append(
                        f"{label} +{i * 4:#x} ({addr:#x}): branch/jump in delay slot: {name} followed by {n2}"
                    )
                # Load sitting in a branch/jump delay slot whose target reads the loaded register
                if is_branch and ldst2 is not None:
                    tgt_idx = None
                    if op in (1, 4, 5, 6, 7):
                        tgt_idx = i + 1 + simm
                    elif op == 2:
                        tgt_addr = (addr & 0xF0000000) | ((w & 0x3FFFFFF) << 2)
                        if (tgt_addr - base) % 4 == 0:
                            tgt_idx = (tgt_addr - base) // 4
                    if tgt_idx is not None and 0 <= tgt_idx < n:
                        nt, rdt, *_ = decode_word(words[tgt_idx])
                        if ldst2 in rdt:
                            issues.append(
                                f"{label} +{i * 4:#x} ({addr:#x}): R3000A delay-slot load hazard: "
                                f"{n2} ${_REGS[ldst2]} in {name} delay slot read at target +{tgt_idx * 4:#x} ({nt})"
                            )

        if is_mf:
            for d in (1, 2):
                if i + d < n:
                    nd, _, _, _, _, hwd, badd = decode_word(words[i + d])
                    if not badd and hwd:
                        issues.append(
                            f"{label} +{i * 4:#x} ({addr:#x}): R3000A HI/LO hazard: "
                            f"{name} followed by {nd} within {d} instruction(s) (needs >= 2)"
                        )
    return issues


def check_mips_bytes(label: str, base: int, raw: bytes, *, allow_invalid: bool = False) -> list[str]:
    if len(raw) % 4 != 0:
        return [f"{label} ({base:#x}): code length {len(raw)} is not 4-byte aligned"]
    if len(raw) < 4:
        return []
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    return check_mips_words(label, base, words, allow_invalid=allow_invalid)


def _spellgag_code_blobs() -> list[tuple[str, int, bytes]]:
    """Assemble all three spell-gag MIPS stubs against minimal synthetic originals (no disc required)."""
    from . import spellgags

    def jal_target(blob: bytes, off: int) -> int:
        w = struct.unpack_from("<I", blob, off)[0]
        return 0x80000000 | ((w & 0x3FFFFFF) << 2)

    out: list[tuple[str, int, bytes]] = []
    # BRIZAD
    b = bytearray(spellgags.BRIZAD_ORIG_LEN)
    b[0x58:0x5C] = bytes.fromhex("031b0200")
    b[0x164:0x168] = bytes.fromhex("0f004228")
    b[0x244:0x248] = bytes.fromhex("dd55030c")
    b[0x25C:0x260] = bytes.fromhex("000022a6")
    b[0x260:0x270] = bytes.fromhex("020022960000000001004224020022a6")
    b[0x33C:0x340] = bytes.fromhex("14106324")
    patched_b = spellgags.patch_brizad(bytes(b))
    stub_b = jal_target(patched_b, 0x264) - spellgags.OVERLAY
    out.append(("spellgags.brizad", spellgags.OVERLAY + stub_b, patched_b[stub_b:]))

    # THUNDER
    t = bytearray(spellgags.THUNDER_ORIG_LEN)
    t[0x3E4:0x3E8] = bytes.fromhex("dd55030c")
    t[0x468:0x470] = bytes.fromhex("1b80043c3c028424")
    t[0x564:0x588] = bytes.fromhex("020042961000033401004224020042a6001402000314020002004314ffff0224000042a6")
    t[0x68C:0x690] = bytes.fromhex("780e6324")
    patched_t = spellgags.patch_thunder(bytes(t))
    gate_t = jal_target(patched_t, 0x468) - spellgags.OVERLAY
    stub_t = jal_target(patched_t, 0x568) - spellgags.OVERLAY
    out.append(("spellgags.thunder_gate", spellgags.OVERLAY + gate_t, patched_t[gate_t:stub_t]))
    out.append(("spellgags.thunder_stub", spellgags.OVERLAY + stub_t, patched_t[stub_t:]))

    # BIO
    bio = bytearray(spellgags.BIO_ORIG_LEN)
    bio[0x6A8:0x6AC] = bytes.fromhex("7d55030c")
    bio[0x600:0x604] = bytes.fromhex("88786324")
    patched_bio = spellgags.patch_bio(bytes(bio))
    stub_bio = jal_target(patched_bio, 0x6A8) - spellgags.OVERLAY
    out.append(("spellgags.bio", spellgags.OVERLAY + stub_bio, patched_bio[stub_bio:]))
    return out


def _snap_json_code_blobs(mod: Path) -> list[tuple[str, int, bytes]]:
    """Locate every MIPS subroutine embedded in mod/limits/*/*.json (`code`, `battle`, `scratch`, `outcomes`)."""
    out: list[tuple[str, int, bytes]] = []
    root = mod / "limits"
    if not root.exists():
        return out
    for p in sorted(root.glob("*/*.json")):
        if p.name.startswith("."):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rel = f"mod/limits/{p.parent.name}/{p.name}"
        entries: list[tuple[str, int, bytes]] = []
        for kind in ("code", "battle", "scratch"):
            key = "hex" if kind == "scratch" else "new"
            for idx, item in enumerate(d.get(kind) or []):
                if not isinstance(item, dict) or key not in item or "at" not in item:
                    continue
                try:
                    raw = bytes.fromhex(str(item[key]).replace(" ", ""))
                    at = int(str(item["at"]), 0)
                except ValueError:
                    continue
                entries.append((f"{rel}:{kind}[{idx}]", at, raw))
        for eff, od in sorted((d.get("outcomes") or {}).items()):
            if not isinstance(od, dict):
                continue
            for idx, item in enumerate(od.get("code") or []):
                if not isinstance(item, dict) or "new" not in item or "at" not in item:
                    continue
                try:
                    raw = bytes.fromhex(str(item["new"]).replace(" ", ""))
                    at = int(str(item["at"]), 0)
                except ValueError:
                    continue
                entries.append((f"{rel}:outcomes.{eff}.code[{idx}]", at, raw))

        for label, at, raw in entries:
            if len(raw) < 8 or len(raw) % 4 != 0:
                continue
            ws = struct.unpack(f"<{len(raw) // 4}I", raw)
            # Only treat blobs containing a `jr ra` (0x03E00008) or pure-valid-MIPS patches >= 8 bytes
            # (skipping meshes, camera tables, and zero reservations).
            if not any(ws):
                continue
            jr_idxs = [i for i, w in enumerate(ws) if w == 0x03E00008]
            if not jr_idxs:
                continue
            end = min(len(ws), jr_idxs[-1] + 2)
            sub = ws[:end]
            invalid_count = sum(1 for w in sub if decode_word(w)[6])
            if invalid_count <= len(sub) * 0.05:
                out.append((label, at, raw[:end * 4]))
    return out


def check_code_patches(mod: Path | None = None) -> list[str]:
    """Static R3000A hardware hazard check across EVERY custom MIPS patch in the project."""
    mod = mod or config.MOD
    problems: list[str] = []

    # 1. cdstream (boot exe + BATTLE.X TIM flush)
    pieces, _ = cdstream.build()
    for addr, raw in pieces:
        if addr in (cdstream.REGION_A[0], cdstream.REGION_B[0], cdstream.REGION_D[0]):
            problems += check_mips_bytes(f"cdstream@{addr:#x}", addr, raw)
    for addr, _old, new in cdstream.battle_tim_flush():
        problems += check_mips_bytes(f"cdstream.battle_tim_flush@{addr:#x}", addr, new)

    # 2. soundtrack SPU reverb clamp (SCUS_941.63/.64/.65)
    problems += check_mips_bytes("soundtrack.reverb_clamp", st.REVERB_CLAMP_ADDR, st.reverb_clamp_bytes())

    # 3. battlecode (Do the Opposite, foe poses, Big Cat rider, Snap! chaos engine)
    problems += check_mips_bytes("battlecode.opposite", bc.CAVE, bc.routines()[0])
    pblob, pat = bc.pose_routines()
    tick_off = pat["tick"] - bc.POSE_TABLES
    problems += check_mips_bytes("battlecode.pose", pat["tick"], pblob[tick_off:])
    problems += check_mips_bytes("battlecode.rider", bc.RIDER_CODE, bc.rider_routine()[0])
    cblob, _ = bc.chaos_routines()
    # Chaos code ends right before the 8-byte SFX offset table + AKAO SFX byte streams
    cwords = struct.unpack(f"<{len(cblob) // 4}I", cblob)
    # Find the end of chaos_draw (`j flat_apply; sw t7, 0x14(a0)` -> `flat_apply` jump)
    last_code = max(
        (i for i, w in enumerate(cwords) if w == 0x03E00008 or (w >> 26) == 2),
        default=len(cwords) - 2,
    ) + 2
    problems += check_mips_bytes("battlecode.chaos", bc.CHAOS_CODE, cblob[:last_code * 4])

    # 4. spellgags (BRIZAD, THUNDER, BIO)
    for label, addr, raw in _spellgag_code_blobs():
        problems += check_mips_bytes(label, addr, raw)

    # 5. All Snap! JSON embedded MIPS subroutines (`code`, `battle`, `scratch`, `outcomes`)
    for label, addr, raw in _snap_json_code_blobs(mod):
        problems += check_mips_bytes(label, addr, raw, allow_invalid=True)

    return problems


def check_snap_patches_in_context(mod: Path, base_disc) -> list[str]:
    """Audit every Snap! JSON code patch (including 1-word patches) in context of its retail binary.

    Standalone blob checks cannot see a retail `lw` sitting one word before a 1-word patch
    (e.g. `MAGIC/H_BLOW.BIN` @ 0xb84 `lw $a3` followed by a patched 0xb88 `addu $v0, $a3, $zero`).
    """
    problems: list[str] = []
    root = mod / "limits"
    if not root.exists():
        return problems
    battle_orig = bytes(base_disc.module(cdstream.BATTLE))

    def audit_spans(label_prefix: str, base_addr: int, blob: bytearray, spans: list[tuple[int, int]]) -> None:
        for at, ln in spans:
            if at % 4 != 0 or ln % 4 != 0 or ln < 4:
                continue
            lo = max(0, at - 4)
            hi = min(len(blob), at + ln + 4)
            words = list(struct.unpack(f"<{(hi - lo) // 4}I", blob[lo:hi]))
            inner = words[1:-1] if (lo < at and hi > at + ln) else words
            if len(inner) > 4 and any(decode_word(w)[6] for w in inner):
                continue
            problems.extend(check_mips_words(f"{label_prefix}@{at:#x}", base_addr + lo, words, allow_invalid=True))

    for p in sorted(root.glob("*/*.json")):
        if p.name.startswith("."):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rel = f"mod/limits/{p.parent.name}/{p.name}"
        eff = d.get("effect")
        if eff:
            try:
                blob = bytearray(base_disc.read(f"MAGIC/{eff}.BIN"))
            except (FileNotFoundError, KeyError, ValueError):
                blob = None
            if blob is not None:
                spans: list[tuple[int, int]] = []
                for item in d.get("code") or []:
                    if not isinstance(item, dict) or "at" not in item or "new" not in item:
                        continue
                    try:
                        at = int(str(item["at"]), 0)
                        raw = bytes.fromhex(str(item["new"]).replace(" ", ""))
                    except ValueError:
                        continue
                    if at + len(raw) > len(blob):
                        blob.extend(b"\x00" * (at + len(raw) - len(blob)))
                    blob[at:at + len(raw)] = raw
                    spans.append((at, len(raw)))
                audit_spans(f"{rel}:MAGIC/{eff}.BIN", 0x80150000, blob, spans)
        if d.get("battle"):
            bblob = bytearray(battle_orig)
            bspans: list[tuple[int, int]] = []
            for item in d.get("battle") or []:
                if not isinstance(item, dict) or "at" not in item or "new" not in item:
                    continue
                try:
                    at = int(str(item["at"]), 0)
                    raw = bytes.fromhex(str(item["new"]).replace(" ", ""))
                except ValueError:
                    continue
                if at + len(raw) <= len(bblob):
                    bblob[at:at + len(raw)] = raw
                    bspans.append((at, len(raw)))
            audit_spans(f"{rel}:BATTLE.X", cdstream.BATTLE_BASE, bblob, bspans)
        for oeff, od in sorted((d.get("outcomes") or {}).items()):
            if not isinstance(od, dict):
                continue
            try:
                oblob = bytearray(base_disc.read(f"MAGIC/{oeff}.BIN"))
            except (FileNotFoundError, KeyError, ValueError):
                continue
            ospans: list[tuple[int, int]] = []
            for item in od.get("code") or []:
                if not isinstance(item, dict) or "at" not in item or "new" not in item:
                    continue
                try:
                    at = int(str(item["at"]), 0)
                    raw = bytes.fromhex(str(item["new"]).replace(" ", ""))
                except ValueError:
                    continue
                if at + len(raw) > len(oblob):
                    oblob.extend(b"\x00" * (at + len(raw) - len(oblob)))
                oblob[at:at + len(raw)] = raw
                ospans.append((at, len(raw)))
            audit_spans(f"{rel}:outcomes.{oeff}", 0x80150000, oblob, ospans)
    return problems


def check_spu_budget(mod: Path | None = None) -> tuple[list[str], list[str]]:
    """Verify combined Seinfeld music + comedy laugh + spell-gag ADPCM fits strictly under BANK_LIMIT (0x7B7C0)."""
    mod = mod or config.MOD
    problems: list[str] = []
    warnings: list[str] = []
    try:
        smp = st.samples()
    except Exception as e:  # noqa: BLE001 (NAS music-ref may be absent in minimal checkouts)
        warnings.append(f"hwcheck SPU budget: skipped ({e})")
        return problems, warnings

    from . import snapsound, spellgags

    used = sum(len(st.encoded(s)) for s in smp)
    laugh_path = mod.parent / snapsound.SOURCE
    if laugh_path.exists():
        import hashlib
        used += len(snapsound._laughter(str(laugh_path), hashlib.sha256(laugh_path.read_bytes()).hexdigest()))
    used += len(spellgags.fart_adpcm())
    end = st.BANK_AT + used
    if end > st.BANK_LIMIT:
        problems.append(
            f"hwcheck SPU RAM: combined custom ADPCM ends at {end:#x}, exceeding STUDIO_B reverb base "
            f"{st.BANK_LIMIT:#x} by {end - st.BANK_LIMIT} bytes"
        )
    return problems, warnings


def check_disc(image: Path, base: Path | None = None, *, check_mdec: bool = True,
               log: Callable[[str], None] | None = None) -> dict:
    """Run a full physical CD-ROM, SPU, boot-patch, and MDEC hardware compliance audit on a built `.bin` disc."""
    emit = log or (lambda _s: None)
    img_path = Path(image).with_suffix(".bin")
    base_path = Path(base).with_suffix(".bin") if base is not None else None
    problems: list[str] = []
    warnings: list[str] = []
    report: dict = {"image": str(img_path), "problems": problems, "warnings": warnings}

    raw_img = cdrom.RawImage(img_path)
    try:
        n = raw_img.sector_count
        mins = n / 4500.0
        report["sectors"] = n
        report["minutes"] = round(mins, 2)
        if n > CDR_80MIN_SECTORS:
            problems.append(f"disc length {n:,} sectors ({mins:.2f} min) exceeds 80-minute CD-R/ODE limit ({CDR_80MIN_SECTORS:,})")
        elif n > CDR_74MIN_SECTORS:
            warnings.append(f"disc length {n:,} sectors ({mins:.2f} min) exceeds 74-minute vintage CD-R limit ({CDR_74MIN_SECTORS:,})")

        pvd = raw_img.sector(16).data
        pvd_le = struct.unpack_from("<I", pvd, 80)[0]
        pvd_be = struct.unpack_from(">I", pvd, 84)[0]
        report["pvd_sectors"] = pvd_le
        if pvd_le != pvd_be or pvd_le != n:
            problems.append(f"ISO9660 PVD volume_space_size mismatch: LE={pvd_le:,} BE={pvd_be:,} actual={n:,}")

        # Full-disc Mode 2 header check (sync, monotonic BCD MSF, mode=2, duplicate subheader)
        bad_sync = bad_msf = bad_mode = bad_subhdr = 0
        chunk = 4096
        raw_img._f.seek(0)
        for base_lba in range(0, n, chunk):
            cnt = min(chunk, n - base_lba)
            buf = raw_img._f.read(cnt * cdrom.RAW_SECTOR)
            mv = memoryview(buf)
            for i in range(cnt):
                lba = base_lba + i
                o = i * cdrom.RAW_SECTOR
                s = mv[o:o + cdrom.RAW_SECTOR]
                if bytes(s[0:12]) != cdrom.SYNC:
                    bad_sync += 1
                if bytes(s[12:15]) != cdrom.msf(lba):
                    bad_msf += 1
                if s[15] != 2:
                    bad_mode += 1
                if bytes(s[16:20]) != bytes(s[20:24]):
                    bad_subhdr += 1
        report["headers"] = {"bad_sync": bad_sync, "bad_msf": bad_msf, "bad_mode": bad_mode, "bad_subhdr": bad_subhdr}
        if bad_sync or bad_msf or bad_mode or bad_subhdr:
            problems.append(f"CD-ROM raw sector header errors: {report['headers']}")

        # EDC / Reed-Solomon P/Q ECC verification on all changed sectors (and ISO dir sectors 16..35)
        diff_secs = bad_f1 = bad_f2 = 0
        base_img = cdrom.RawImage(base_path) if (base_path and base_path.exists()) else None
        try:
            bn = base_img.sector_count if base_img else 0
            raw_img._f.seek(0)
            if base_img:
                base_img._f.seek(0)
            for base_lba in range(0, n, chunk):
                cnt = min(chunk, n - base_lba)
                buf = raw_img._f.read(cnt * cdrom.RAW_SECTOR)
                bcnt = max(0, min(cnt, bn - base_lba)) if base_img else 0
                bbuf = base_img._f.read(bcnt * cdrom.RAW_SECTOR) if (base_img and bcnt > 0) else b""
                for i in range(cnt):
                    lba = base_lba + i
                    o = i * cdrom.RAW_SECTOR
                    s = buf[o:o + cdrom.RAW_SECTOR]
                    same = bool(base_img and i < bcnt and s == bbuf[o:o + cdrom.RAW_SECTOR])
                    if same and not (16 <= lba <= 35):
                        continue
                    if not same:
                        diff_secs += 1
                    if lba >= n - disc.POSTGAP and not any(s[16:]):
                        continue
                    if not any(s[16:]):
                        continue
                    sec = bytearray(s)
                    if sec[18] & cdrom.SUBMODE_FORM2:
                        stored = int.from_bytes(sec[2348:2352], "little")
                        if stored and cdrom.edc(memoryview(sec)[16:2348]) != stored:
                            bad_f2 += 1
                    else:
                        cdrom.finish_sector(sec)
                        if bytes(sec) != s:
                            bad_f1 += 1
        finally:
            if base_img:
                base_img.close()
        report["ecc"] = {"checked_changed": diff_secs, "bad_form1_ecc": bad_f1, "bad_form2_edc": bad_f2}
        if bad_f1 or bad_f2:
            problems.append(f"CD-ROM EDC/ECC errors: Form1={bad_f1}, Form2={bad_f2}")
        emit(f"cdrom: {n:,} sectors ({mins:.2f} min), {diff_secs:,} changed, bad_f1_ecc={bad_f1}, bad_f2_edc={bad_f2}")
    finally:
        raw_img.close()

    # Boot executable, BATTLE.X hardware patches, SPU RAM bounds, and MDEC bitstreams
    d = disc.Disc.open(img_path)
    try:
        exe_path = next(e.path for e in d.iso.root.children if e.path.startswith(("SCUS_", "SLUS_")))
        exe = d.read(exe_path)
        spu_addr, spu_data = spu.bank(d.read("SOUND/INSTR.ALL"))
        spu_end = spu_addr + len(spu_data)
        report["spu"] = {"start": hex(spu_addr), "end": hex(spu_end), "headroom_to_7b7c0": st.BANK_LIMIT - spu_end}
        if spu_end > st.BANK_LIMIT:
            problems.append(f"SOUND/INSTR.ALL ends at {spu_end:#x}, past SPU STUDIO_B reverb base {st.BANK_LIMIT:#x}")

        rev_off = 0x800 + (st.REVERB_CLAMP_ADDR - 0x80010000)
        reverb_clamped = exe[rev_off:rev_off + len(st.REVERB_CLAMP_FF7)] == st.reverb_clamp_bytes()
        report["reverb_clamp_installed"] = reverb_clamped
        if spu_end > 0x79020 and not reverb_clamped:
            problems.append(
                f"{exe_path}: SPU reverb clamp missing while SOUND/INSTR.ALL reaches {spu_end:#x} > 0x79020 "
                "(reverb=4 maps like MDS7ST1 and World Map will overwrite Seinfeld samples!)"
            )

        battle_mod = d.module(cdstream.BATTLE)
        flush_sites = cdstream.battle_tim_flush()
        flush_installed = all(
            bytes(battle_mod[a - cdstream.BATTLE_BASE:a - cdstream.BATTLE_BASE + len(new)]) == new
            for a, _old, new in flush_sites[1:]
        )
        report["battle_tim_flush_installed"] = flush_installed
        if not flush_installed:
            warnings.append("BATTLE/BATTLE.X does not have the T643 TIM VRAM flush installed")

        # Verify all four FIELD.BIN per-vertex scratchpad workspaces are moved onto stack frames
        # whenever any party BCX or map BSX mesh exceeds 120 vertices (otherwise DuckStation/Beetle
        # PSX collapse v >= 127 to screen center and real PS1 hardware hits a DBE Bus Error).
        from .fieldmodel import mod as fm_mod, psx as fm_psx
        field_mod = bytes(d.field_module())
        max_field_verts = 0
        for e in d.iso.find("FIELD").children:
            if not e.path.endswith((".BCX", ".BSX")):
                continue
            try:
                mf = fm_psx.ModelFile.from_file(d.read(e.path))
            except (ValueError, IndexError):
                continue
            for mesh in mf.meshes:
                if len(mesh.vertices) > max_field_verts:
                    max_field_verts = len(mesh.vertices)
        ws_status = {
            name: all(struct.unpack_from("<I", field_mod, at)[0] == new for at, _, new in words)
            for name, _, words in fm_mod.FIELD_SCRATCHPAD_PATCHES
        }
        report["field_scratchpad_workspaces"] = {"max_vertices": max_field_verts, "patched": ws_status}
        if max_field_verts > fm_mod.SCRATCHPAD_VERTICES:
            missing_ws = [name for name, ok in ws_status.items() if not ok]
            if missing_ws:
                problems.append(
                    f"FIELD/FIELD.BIN: scratchpad workspace patch missing for {', '.join(missing_ws)} "
                    f"while field meshes reach {max_field_verts} vertices (> {fm_mod.SCRATCHPAD_VERTICES}: "
                    "causes DuckStation/Beetle spikes and real-PS1 0x1F800400 DBE black screen)"
                )

        if base_path and base_path.exists():
            db = disc.Disc.open(base_path)
            try:
                problems.extend(check_snap_patches_in_context(config.MOD, db))
                if check_mdec:
                    changed_movies = 0
                    bad_frames = 0
                    max_codes = 0
                    for mp in movie.movie_paths(d):
                        em, eb = d.iso.find(mp), db.iso.find(mp)
                        rm, rb = d.image.raw(em.lba, em.sectors), db.image.raw(eb.lba, eb.sectors)
                        if rm == rb:
                            continue
                        changed_movies += 1
                        mm = movie.Movie.parse(mp, rm)
                        for f in mm.frames:
                            fd = mm.frame_data(f)
                            cf, mg, q, ver = mdec.header(fd)
                            if len(fd) % 4 != 0 or mg != mdec.MAGIC or ver not in (1, 2) or not (1 <= q <= 63):
                                bad_frames += 1
                                problems.append(f"MDEC {mp} f{f.index}: invalid header/alignment")
                                continue
                            try:
                                _, _, _, _, codes = mdec.decode_levels(fd, f.width, f.height)
                                max_codes = max(max_codes, codes)
                                if cf < mdec.codes_field(codes):
                                    bad_frames += 1
                                    problems.append(f"MDEC {mp} f{f.index}: codes_field {cf} < {mdec.codes_field(codes)}")
                            except Exception as ex:  # noqa: BLE001
                                bad_frames += 1
                                problems.append(f"MDEC {mp} f{f.index}: {ex}")
                    report["mdec"] = {"changed_movies": changed_movies, "bad_frames": bad_frames, "max_codes": max_codes}
                    emit(f"mdec: {changed_movies} changed movies, {bad_frames} bad frames, max_codes={max_codes}")
            finally:
                db.close()
    finally:
        d.close()

    return report
