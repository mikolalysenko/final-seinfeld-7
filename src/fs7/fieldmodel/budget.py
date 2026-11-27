"""The field-model RAM budget per map (T345, docs/MODELS.md "Field-model RAM per map").

When a map loads, FIELD.BIN's model loader (0x800AA930) lays out, from a fixed address up:

* the runtime model records (0x800ADAA4) at `RECORDS` (0x80138250, a constant of the
  executable at 0x8004A62C): 12 bytes, then per loaded model 36 + 4 per bone + 32 per part +
  16 per animation (a party member counts at least 3 animations);
* each loaded party member's BCX (0x800ADC90): the file up to its model section (the meshes and
  animations; the header block is copied out into its record and dropped);
* the map's BSX (0x800AC35C): copied in up to its model section;
* then, from the BSX's model section on, each loaded model's GPU packets (0x800ACBA0):
  32 per bone + 2 x the part's packet bytes (double-buffered). The BSX header's "runtime buffer"
  is the reservation for every model in the file; only the loaded ones are written.

A model loads when its DAT section 7 record has byte 5 set (the map enables it, e.g. the whole cast
for a group scene) or, for a party member (byte 7 = character 1-9), when he is in the party.

While the player can move (FIELD 0x800A14D8, every frame), the field preloads the nearest
gateway's destination into **0x801B0000**: the next map's MIM, or for a world-map exit the world
map's 137 sectors (280,576 bytes). Anything the field keeps above 0x801B0000 is overwritten; the
packets there turn into garbage GPU commands and the next DMA hangs the console (PCSX ReARMed hangs
inside retro_run). FF7's own maps all end below it (Cosmo Canyon's COS_BTM, the tightest,
2,504 bytes under with all eight party models); T345 found the mod's COS_BTM 66,964 bytes over
(105,660 with Frank in the party), which hung its arrival scene. `LIMIT` is that address.

`live_end(...)` computes where a map's models end for a given party; `worst_case` assumes the three
costliest party members the map doesn't enable itself are in the party. `check(...)` runs every map
of a build against the limit and a ratchet baseline (`mod/models/field/budget.toml`).

**The BSX on its way in** (T470, from a GAIA_2 probe: canaries in RAM, out/gaia2-check on the NAS):
the loader decompresses the map's whole BSX at 0x801B0000, the same buffer the gateway preload uses
(the probe found all of it there, byte for byte, at the map's first tick), and then copies the whole
file down to its place in the heap; the packets are written from its model section on, which is why
`live_end` counts the BSX only that far. The buffer holds `PRELOAD_MAX` = 0x4E000 bytes (319,488, up to
0x801FE000; the preload itself only takes a MIM under that size), with the stack above it (its
deepest seen: 0x801FFAB8). `check_sizes(...)` fails the build when a decompressed BSX is larger.
FF7's largest is GAIA_2's 246,492 bytes.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .psx import PARTY_FILES, ModelFile

RECORDS = 0x80138250      # SCUS 0x8004A62C: the runtime model records, the start of the field-model heap
LIMIT = 0x801B0000        # the gateway preload's destination (FIELD 0x800A166C): models must end below it
BUDGET = LIMIT - RECORDS  # 490,928 bytes for records, party BCX, the BSX and the loaded models' packets
PRELOAD_MAX = 0x4E000     # a decompressed BSX must fit the buffer at LIMIT it is unpacked into (T470)
EXEMPT_PREFIXES = ("BLACKBG",)   # FF7's debug scene-select maps: over even on FF7's disc (BLACKBG2 by 55,152)


@dataclass
class Entry:
    index: int
    face: int
    bones: int
    parts: int
    anims: int
    enabled: bool
    character: int        # 1-9 party member (bones and parts in the BCX), else 0

    @property
    def party(self) -> bool:
        return 1 <= self.character <= 9


def entries(dat_section7: bytes) -> list[Entry]:
    n = int.from_bytes(dat_section7[2:4], "little")
    out = []
    for i in range(n):
        e = dat_section7[4 + 8 * i:12 + 8 * i]
        out.append(Entry(i, e[0], e[1], e[2], e[3], bool(e[5]), e[7]))
    return out


@dataclass
class Bcx:
    data: int      # bytes the loader keeps: the file up to its model section
    packets: int   # its runtime packets (32 per bone + 2 x part packets)

    @classmethod
    def of(cls, raw: bytes) -> "Bcx":
        mf = ModelFile.parse(raw)
        return cls(int.from_bytes(raw[4:8], "little"), mf.model_buffer(mf.models[0]))


@dataclass
class MapBudget:
    name: str
    end: int                       # where the loaded models end (worst case unless `party` was given)
    records: int
    bcx: int
    bsx: int
    packets: int
    loaded: list[int] = field(default_factory=list)   # section 7 indices loaded
    party: tuple[int, ...] = ()                       # party members assumed in the party

    @property
    def margin(self) -> int:
        return LIMIT - self.end


def _record(e: Entry) -> int:
    anims = max(e.anims, 3) if e.party else e.anims
    return 36 + 4 * e.bones + 32 * e.parts + 16 * anims


def live_end(name: str, bsx_raw: bytes, ents: list[Entry], bcx: dict[int, Bcx],
             party: set[int] | None = None) -> MapBudget:
    """Where the map's models end in RAM. `party`: the characters in the party (1-9);
    None = the worst case (the three costliest party members the map doesn't load anyway)."""
    mf = ModelFile.parse(bsx_raw)
    if len(mf.models) != len(ents):
        raise ValueError(f"{name}: DAT section 7 has {len(ents)} models, the BSX {len(mf.models)}")

    def packets(e: Entry) -> int:
        return bcx[e.character].packets if e.party else mf.model_buffer(mf.models[e.index])

    def cost(e: Entry) -> int:
        return _record(e) + packets(e) + (bcx[e.character].data if e.party else 0)

    on = [e for e in ents if e.enabled]
    off = [e for e in ents if not e.enabled and e.party]
    if party is None:
        extra = sorted(off, key=cost, reverse=True)[:3]
    else:
        extra = [e for e in off if e.character in party]
    on = sorted(on + extra, key=lambda e: e.index)
    rec = 12 + sum(_record(e) for e in on)
    bcx_bytes = sum(bcx[e.character].data for e in on if e.party)
    bsx = int.from_bytes(bsx_raw[4:8], "little")
    pk = sum(packets(e) for e in on)
    return MapBudget(name, RECORDS + rec + bcx_bytes + bsx + pk, rec, bcx_bytes, bsx, pk,
                     [e.index for e in on], tuple(sorted(e.character for e in extra)))


def read_baseline(path: Path) -> dict[str, dict]:
    """mod/models/field/budget.toml: [over.MAP] margin = -N, task = "T…" (maps over the limit today,
    each with the task that fixes it: the check fails if one gets worse or a new map goes over)."""
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text()).get("over", {})


def survey(lib, files: dict[str, bytes] | None = None) -> list[MapBudget]:
    """Every map's worst case on a disc (a Library over a base or built image), with `files`
    (FIELD/X -> decompressed bytes, e.g. an import's result) taking precedence."""
    from .. import lzss
    from ..field import FieldDat
    files = files or {}

    def raw(path: str) -> bytes:
        if path in files:
            return files[path]
        if path in lib.overrides:
            return lib.overrides[path]
        return lzss.decompress(lib.disc.read(path))

    bcx = {k: Bcx.of(raw(f"FIELD/{n}.BCX")) for k, n in PARTY_FILES.items()}
    out = []
    for e in lib.disc.iso.find("FIELD").children:
        if not e.path.endswith(".BSX"):
            continue
        name = e.path.split("/")[-1][:-4]
        try:
            bsx = raw(e.path)
            ModelFile.parse(bsx)
            dat = FieldDat.parse(raw(f"FIELD/{name}.DAT"))
        except (ValueError, KeyError, FileNotFoundError):
            continue          # dead 1-sector stubs (WM*, TRAP, PASS …)
        ents = entries(dat.sections[6])
        if len(ents) != len(ModelFile.parse(bsx).models):
            continue          # 9 debug/stub maps whose tables differ
        out.append(live_end(name, bsx, ents, bcx))
    return out


def check(budgets: list[MapBudget], baseline: dict[str, dict]) -> tuple[list[str], list[str]]:
    """(problems, notes): a map past the limit that the baseline doesn't list, or past its listed
    margin, is a problem; listed maps still over are notes."""
    problems, notes = [], []
    for b in sorted(budgets, key=lambda b: b.margin):
        if b.margin >= 0 or b.name.startswith(EXEMPT_PREFIXES):
            continue
        base = baseline.get(b.name)
        what = (f"{b.name}: field models end at {b.end:#x}, {-b.margin:,} bytes past {LIMIT:#x} "
                f"(records {b.records:,}, party BCX {b.bcx:,}, BSX {b.bsx:,}, packets {b.packets:,}"
                + (f"; party {'+'.join(PARTY_FILES[c] for c in b.party)}" if b.party else "") + ")")
        if base is None:
            problems.append(what + ": the gateway preload overwrites them and the console hangs "
                            "(docs/MODELS.md \"Field-model RAM per map\")")
        elif b.margin < int(base.get("margin", 0)):
            problems.append(what + f": worse than the {int(base['margin']):,} listed for {base.get('task', '?')} "
                            "in mod/models/field/budget.toml")
        else:
            notes.append(what + f" (known, {base.get('task', '?')})")
    return problems, notes


def bsx_sizes(lib, files: dict[str, bytes] | None = None) -> dict[str, int]:
    """Every BSX on a disc (a Library over a base or built image): map name -> decompressed bytes,
    `files` (FIELD/X -> decompressed bytes) taking precedence. Stubs included: they are tiny."""
    from .. import lzss
    files = files or {}
    out = {}
    for e in lib.disc.iso.find("FIELD").children:
        if not e.path.endswith(".BSX"):
            continue
        name = e.path.split("/")[-1][:-4]
        if e.path in files:
            out[name] = len(files[e.path])
        elif e.path in lib.overrides:
            out[name] = len(lib.overrides[e.path])
        else:
            try:
                out[name] = len(lzss.decompress(lib.disc.read(e.path)))
            except (ValueError, IndexError):
                continue      # not LZSS (dead stubs)
    return out


def check_sizes(sizes: dict[str, int]) -> list[str]:
    """A problem per map whose decompressed BSX does not fit the buffer at 0x801B0000 (PRELOAD_MAX)."""
    return [f"{name}: BSX is {n:,} bytes decompressed, {n - PRELOAD_MAX:,} past the {PRELOAD_MAX:,} "
            f"({PRELOAD_MAX:#x}) the loader unpacks it into at {LIMIT:#x} (the stack is above; "
            "docs/FORMATS.md \"Field models\", In RAM)"
            for name, n in sorted(sizes.items(), key=lambda x: -x[1]) if n > PRELOAD_MAX]
