"""`fs7 limits record WHO SLOT`: a Snap! used in a battle in the headless emulator, recorded whole (T315).

    uv run fs7 limits record jerry 1-1
    uv run fs7 limits record george 2-1 --battle 300

Any party member, any slot: the run starts from the opening's first field state (cached per build by the
scenario runner), warps to MD1_1 where the field menu works, makes the savemap party that member alone
(the Snap! level, every slot of the level up to this one learned, the gauge full, 999 HP), lets the game's
party refresh copy the level's limit records into the battle cache, starts the battle (300, two MPs, by
default), holds the enemies still with HP to spare and uses the Snap! on the first. Two takes with the
same inputs, as `fs7 summons record` does for the Cameos:

* **FF7**: the base disc, the same member and slot (FF7's limit there);
* **the mod**: a clone of the newest build (this branch's, else main's) with *this checkout's* Snap!s put
  in (`snaps.patch_image`: the limit records, slots and growth, the names and help, the attacker's clips
  and scripts and the effect files' edits of mod/limits/), so a build days older than mod/ still shows the
  Snap! as the checkout has it.

Written to out/<branch>/snaps/<who>-<slot>/ (compare.mp4, mod.mp4, ff7.mp4, sheet.png, pairs.png,
report.json, the same files as a Cameo's). The studio's Snaps tab lists them for every branch.
"""

from __future__ import annotations

import json
import shutil
import struct
import time
from pathlib import Path

import numpy as np

from . import cameos, config, limits
from .cameos import FPS, EVERY, Take
from .emu.battle import REEL_START, TIFA_REELS

BATTLE = 300                 # two MPs: FF7's limit cameras are framed for enemies their size (324's Guard Scorpion
                             # fills Cross-slash's frame); `--battle 324` for one big target
TOUGH = 60000                # the enemy's HP for the take: a Snap! must not kill it before it is over
TAIL = 150                   # frames kept after the action ends (the damage numbers, the return)
EFFECT_THREADS = 0x80162080    # u16: the effect threads running (an effect's watchdog retires below 2: SLDFANG 0x0)
ACTION_TARGETS = 0x801517F0  # the action's target per hit, one byte each (Omnislash's 15; BUSHIN2 reads it, T407)
MOST = 6000                  # frames an action may take (Omnislash and the level-4s are long)
FILES = cameos.FILES
CACHE_RECORDS = 0xB4         # party battle cache: the level's three limit records (docs/LIMITS.md); target flags at +0x0C

# FF7 party key -> savemap character id (KERNEL sections 2 and 3, the battle's party order)
CHAR = {k: i for i, k in enumerate(limits.CHARACTERS)}


def folder(key: str, branch: str | None = None) -> Path:
    from .tasks import channel
    return config.OUT / (branch or channel()) / "snaps" / key


def who_key(who: str, cast: dict | None = None) -> str:
    """FF7 party key for `who`: a key (cloud), a cast name (jerry, "Lil Jerry") or a savemap id."""
    if str(who).isdigit():
        return limits.CHARACTERS[int(who)]
    stems = limits.character_files(cast if cast is not None else _cast())
    k = stems.get(limits._slug(str(who)))
    if k is None:
        raise KeyError(f"no party member called {who!r} (use {', '.join(sorted(stems))})")
    return k


def _cast() -> dict:
    import tomllib
    p = config.MOD / "cast.toml"
    return tomllib.loads(p.read_text()) if p.exists() else {}


def snap_key(key: str, slot: str, cast: dict | None = None) -> str:
    """The recording's folder name: the cast name and the slot (jerry-1-1)."""
    name = ((cast if cast is not None else _cast()).get("party") or {}).get(key) or key
    return f"{limits._slug(name).replace('_', '-')}-{slot}"


def party_of(char: int, allies: tuple[int, ...] = (), party_slot: int = 0) -> list[int]:
    """The savemap party order: `char` in party slot `party_slot` (0-2), `allies` in the other places. A caster
    outside slot 0 with too few allies gets fillers (Jerry, George, Elaine: whoever is not the caster)."""
    if not 0 <= party_slot <= 2:
        raise ValueError(f"party slot {party_slot}: use 0, 1 or 2")
    others = [a for a in allies if a != char]
    for a in FILLERS:
        if len(others) >= party_slot:
            break
        if a != char and a not in others:
            others.append(a)
    return others[:party_slot] + [char] + others[party_slot:]


FILLERS = (0, 1, 2)              # Cloud, Barret, Tifa (Jerry, George, Elaine): in the party ahead of a later caster


def setup(m, char: int, slot: str, weapon: int | None = None, allies: tuple[int, ...] = (),
          party_slot: int = 0) -> None:
    """The savemap party: `char` (in `party_slot`, `allies` and fillers around it: `party_of`) at `slot`'s
    Snap! level with the level's slots up to it learned, the gauge full, 999 HP; then the field menu's party
    refresh (it copies the level's limit records). Allies get OUTCOME_HP of 999 HP and an empty gauge."""
    from .emu import savemap as SM
    level, n = (int(x) for x in slot.split("-"))
    learned = int.from_bytes(m.read(SM.record(char) + SM.REC["learned"][0], 2), "little")
    learned |= sum(1 << (3 * (level - 1) + i) for i in range(n))
    vals = {"limit_level": level, "limit_gauge": 255, "learned": learned, "hp": 999, "base_hp": 999,
            "max_hp": 999, "mp": 999, "base_mp": 999, "max_mp": 999}
    if char in (6, 7):
        vals["id"] = char            # New Game keeps Young Cloud and Sephiroth in these records
    if weapon is not None:
        vals["weapon"] = weapon
    chars = {char: SM.CharSetup(char, vals)}
    party = party_of(char, allies, party_slot)
    for a in party:
        if a != char:
            chars[a] = SM.CharSetup(a, {"hp": OUTCOME_HP, "base_hp": 999, "max_hp": 999, "limit_gauge": 0})
    SM.apply(m, SM.Setup(party=party, chars=chars))


# Peterman's Catalogue (Cait Sith's Slots, T377): the reels' stopped symbols, u8 per reel (0-5), written when
# the third reel stops and read when the action starts. Two copies; poking both just after the reel menu
# closes forces the outcome (seen on the base disc: every outcome below played, FF7's own effect and numbers).
# Any combination not listed is Toy Box. Allies: Transform fails ("Fail to Union.") without a full party, and
# the ally outcomes need someone to show them on.
REEL_SYMBOLS = (0x800F576C, 0x80163774)
OUTCOMES = {"game-over": (0, 0, 0), "death-joker": (0, 0, 1), "summon": (1, 1, 1), "toy-soldier": (2, 2, 2),
            "lucky-girl": (3, 3, 3), "mog-dance": (4, 4, 4), "transform": (5, 5, 5), "toy-box": (4, 0, 1),
            "toy-box-weight": (4, 0, 1), "toy-box-hammer": (4, 0, 1), "toy-box-chocobo": (4, 0, 1),
            "toy-box-hut": (4, 0, 1)}
# Toy Box picks one of seven sub-effects at random (RNG): limit effect 0x46 RAKUSEKI's rocks, 0x47 TSURARA's
# icicles, 0x48-0x4B TOYBOX's "?" weight, hammer, giant chocobo and moogle hut, 0x4C COMETEO's comet. The pick
# is a byte at both addresses below; holding it for the action's first second plays that one (seen on the base
# disc and the mod; the damage stays the roll FF7 made).
TOY_BOX_PICK = (0x80151906, 0x8016379A)
TOY_BOX_EFFECT = {"toy-box-weight": 0x48, "toy-box-hammer": 0x49, "toy-box-chocobo": 0x4A, "toy-box-hut": 0x4B}
OUTCOME_ALLIES = (0, 1)          # Jerry and George (Cloud and Barret), in the party from New Game
HARMLESS = ("lucky-girl", "mog-dance", "transform", "death-joker")   # outcomes that never hurt the enemy
OUTCOME_HP = 400                 # the allies' HP: Mog Dance and Transform visibly restore it
OUTCOME_TAIL = 420               # frames kept after an outcome's turn ends: Death Joker's party collapse, Game Over's

# Uncle Leo's forms (Vincent's x-1 transformations, T392): after the change the form acts on its own every turn,
# picking one of its two attacks at random. The take goes on through the form's turns until both attacks have
# played (at most FORM_TURNS turns); CURRENT (the action executing) names each one: command 0x14, the attack
# its KERNEL copy (0x70-0x79 = limit ids 0xBE-0xC7, FORM_COPY below them).
FORM_SLOTS = ("1-1", "2-1", "3-1", "4-1")
FORM_TURNS = 8
FORM_COPY = 0xBE - 0x70
FORM_MOST = 9000                 # frames: the change and up to FORM_TURNS turns with the ATB waits between them
FORM_IDLE = 150                  # frames in the idle that end a form's take: Satan Slam idles 92 between its two
                                 # scripts (the ATB wait between turns is about 300)
                                 # enemies fading and the victory come after it


def split_slot(slot: str) -> tuple[str, str | None]:
    """'2-1:toy-box' -> ('2-1', 'toy-box'): an outcome only for Cait Sith's Slots."""
    slot, _, outcome = slot.partition(":")
    if outcome and outcome not in OUTCOMES:
        raise ValueError(f"outcome {outcome!r}: use {', '.join(OUTCOMES)}")
    return slot, outcome or None


REEL_COPY = 0x95 - 0x62          # Elaine's limits 0x95-0x9B have KERNEL copies 0x62-0x68 the chain plays (and names)


def reels(b, shoot, start: int = REEL_START, who: int = 0) -> dict:
    """Elaine's Snap! (T326): her Limit row has no list. Circle opens one slot reel per learned Snap! of her level
    and below (New Game's 1-1 and the level's slots up to this one: three for 3-2), each stopped with Circle; then
    the chain plays them in order, a Miss skipping its Snap!, on the game's target. The recording starts at the
    reels, so the take shows them."""
    from .emu.battle import MENU, MENU_ACTION
    m = b.m
    entry = b._note("limit", who=who, what="reels", target=None)
    b._command(who, "limit")
    m.record()
    m.tap("circle", 4, 2)
    m.run_until(lambda: m.u16(MENU) == TIFA_REELS, 120, what="Elaine's slot reels")
    entry["presses"] = b.stop_reels(start, shoot)
    entry["action"] = m.u16(MENU_ACTION) + 0x80
    return entry


REEL_POS = 0x800F338C            # u16 per reel: its strip position, +1 a frame while it spins; a stop snaps it on to
                                 # the next multiple of 8. The symbol under the window (REEL_SYMBOLS[0], live) changes
                                 # at 2 mod 8, so a press at 2-6 mod 8 stops on the symbol showing (T395).


def _stop_reels_on(m, shoot, want: tuple[int, int, int], most: int = 2400) -> None:
    """Stop each reel when `want`'s symbol is under its window, so a forced outcome's take shows the matching stop
    (recorder only; the symbols are still poked as the menu closes, in case a reel lacks the symbol)."""
    from .emu.battle import MENU
    t = m.frames
    reel = 0
    while reel < 3 and m.u16(MENU) == 0x1A and m.frames - t < most:
        pos = m.u16(REEL_POS + 2 * reel)
        ready = m.read(REEL_SYMBOLS[0] + reel, 1)[0] == want[reel] and 2 <= pos % 8 <= 5 and m.frames - t > 30
        m.run(1, "circle" if ready else None)
        shoot(m)
        if not ready:
            continue
        for _ in range(16):                       # let the press register and the reel settle
            m.run(1)
            shoot(m)
        if m.u16(MENU) != 0x1A or _stopped(m, reel):
            reel += 1                             # (a press the reels were not ready for: try that reel again)


def _stopped(m, reel: int) -> bool:
    pos = m.u16(REEL_POS + 2 * reel)
    m.run(1)
    return m.u16(REEL_POS + 2 * reel) == pos

def catalogue(b, shoot, outcome: str | None = None, who: int = 0) -> dict:
    """Cait Sith opens menu 0x1A directly, without a normal limit list.

    Record the three reels too; their ordinary result is left to the game, or, with `outcome` (OUTCOMES),
    forced by writing the stopped symbols as the reel menu closes.
    The first press may arrive while the reel controls are still locked.
    """
    from .emu.battle import MENU, MENU_ACTION
    m = b.m
    entry = b._note("limit", who=who, what="catalogue", target=None)
    b._command(who, "limit")
    m.record()
    m.tap("circle", 4, 2)
    m.run_until(lambda: m.u16(MENU) == 0x1A, 120, what="Peterman's catalogue reels")
    if outcome:
        _stop_reels_on(m, shoot, OUTCOMES[outcome])
    for i in range(8):
        for f in range(44):
            m.run(1, "circle" if 28 <= f < 32 else None)
            shoot(m)
            if m.u16(MENU) != 0x1A:
                entry["presses"] = i + 1
                entry["action"] = m.u16(MENU_ACTION) + 0x80
                entry["symbols"] = list(m.read(REEL_SYMBOLS[0], 3))
                if outcome:
                    for at in REEL_SYMBOLS:
                        m.poke(at, bytes(OUTCOMES[outcome]))
                    entry["outcome"] = outcome
                return entry
    raise ValueError("Peterman's catalogue reels did not finish")


def run(m, image: Path, char: int, slot: str, battle: int = BATTLE, tail: int = TAIL, log=print,
        reel_start: int = REEL_START, outcome: str | None = None, party_slot: int = 0,
        prep: dict | None = None) -> tuple[Take, dict]:
    """One take: boot `image` to MD1_1 (cached), set the party up (the caster in `party_slot`), start `battle`,
    use the Snap! in `slot` on the first enemy and keep every EVERY-th frame with the sound until `tail` frames
    after it ends. Returns the take and facts (the limit id used, the animation slots the attacker played, when).
    `prep` (T408, support Snap!s): {"hp": n, "status": [FF7 names]} put on every party member once the battle
    shows, so a heal, a cure or a barrier has something to show; `party_state` (always) lists every party member's
    HP, conditions and gauge as the Snap! starts and after the take."""
    from . import scenario
    from .emu import ram as R
    from .emu.battle import A_HP, A_MAX_HP, CURRENT, Battle, actor_addr, condition_names
    image = Path(image).with_suffix(".cue")
    scenario.reach_start(m, image, {"from": "opening", "warp": "MD1_1"}, log=log)
    m.run(30)
    allies = OUTCOME_ALLIES if outcome else ()
    party = party_of(char, allies, party_slot)
    me = party.index(char)                       # the caster's battle actor (= its party slot)
    mates = [k for k in range(len(party)) if k != me]
    setup(m, char, slot, allies=allies, party_slot=party_slot)
    b = Battle(m).start(battle)
    b.freeze_enemies()
    enemies = sorted(b.enemies())
    for k in enemies:
        m.poke(actor_addr(k) + A_HP, struct.pack("<II", TOUGH, TOUGH))
    m.run(150)                       # the party model is set up after the battle shows
    for k in range(len(party)) if prep else ():
        if prep.get("hp"):
            m.poke(actor_addr(k) + A_HP, struct.pack("<H", int(prep["hp"])))
        if prep.get("status"):
            b.inflict(k, *prep["status"])
    if prep:
        m.run(30)

    def party_state() -> list[dict]:
        from .emu import savemap as SM
        return [{"slot": k, "hp": m.u16(actor_addr(k) + A_HP), "max_hp": m.u16(actor_addr(k) + A_MAX_HP),
                 "status": hex(m.u32(actor_addr(k))), "conditions": condition_names(m.u32(actor_addr(k))),
                 "gauge": m.u8(SM.CACHE + SM.CACHE_SIZE * k + SM.CACHE_FIELDS["limit_gauge"][0])}
                for k in range(len(party))]
    hp0 = sum(m.u32(actor_addr(k) + A_HP) for k in enemies)
    each0 = [m.u32(actor_addr(k) + A_HP) for k in enemies]
    level, n = (int(x) for x in slot.split("-"))
    kept: list[np.ndarray] = []
    anim: list[tuple[int, int, int]] = []          # (kept frame, script, slot) at each change
    count = [0]
    foe_anim: dict[int, list[tuple[int, int]]] = {k: [] for k in enemies}   # (kept frame, script) per foe (T415)

    def shoot(mm) -> None:
        i = count[0]
        count[0] += 1
        s = (mm.u8(R.ANIM_SCRIPT + R.BATTLE_MODEL_STRIDE * me), mm.u8(R.ANIM_SLOT + R.BATTLE_MODEL_STRIDE * me))
        if not anim or anim[-1][1:] != s:
            anim.append((len(kept), *s))
        for k in enemies:            # each foe's animation script at each change: its flinches are the hits shown
            fs = mm.u8(R.ANIM_SCRIPT + R.BATTLE_MODEL_STRIDE * k)
            if not foe_anim[k] or foe_anim[k][-1][1] != fs:
                foe_anim[k].append((len(kept), fs))
        if i % EVERY == 0 and mm.frame is not None:
            kept.append(cameos.same_size(mm.frame, kept[0].shape if kept else cameos.SIZE))

    first = enemies[0] if enemies else None
    from .emu import savemap as SM
    record = m.read(SM.CACHE + SM.CACHE_SIZE * me + CACHE_RECORDS + 28 * (n - 1), 28)
    if not record[0x0C] & 0x02:      # the cursor starts on the party (Clear Tranquil, Healing Wind): the game's default
        first = None
    b.wait_turn(me)
    state0 = party_state()           # before the menu: FF7 applies a Snap!'s effect when the action starts
    if char == CHAR["tifa"]:
        entry = reels(b, shoot, reel_start, me)
    elif char == CHAR["cait_sith"] and slot == "2-1":
        entry = catalogue(b, shoot, outcome, me)
    else:
        entry = b.act("limit", n - 1, first, me, wait=False)
        m.record()
    t = m.frames
    started, idle = False, 0
    targets: list[int] = []
    party0 = [m.u16(actor_addr(k) + A_HP) for k in mates] if outcome else []
    form = char == CHAR["vincent"] and slot in FORM_SLOTS
    forms: list[dict] = []                         # Leo's form actions: attack, when, damage
    last_cur = m.read(CURRENT, 8)
    hp_prev = sum(m.u32(actor_addr(k) + A_HP) for k in enemies)
    each_prev = [m.u32(actor_addr(k) + A_HP) for k in enemies]
    status_prev = [m.u32(actor_addr(k)) for k in enemies]
    most = FORM_MOST if form else MOST
    while (form or b.actor(me).atb == 0xFFFF) and m.frames - t < most and b.in_battle():   # a form's ATB refills between its turns
        if outcome in TOY_BOX_EFFECT and m.frames - t < 60:
            for at in TOY_BOX_PICK:
                m.poke(at, bytes([TOY_BOX_EFFECT[outcome]]))
        m.run(1)
        shoot(m)
        script = m.u8(R.ANIM_SCRIPT + R.BATTLE_MODEL_STRIDE * me)
        if script >= 60 and not started:
            targets = list(m.read(ACTION_TARGETS, 16))
        started |= script >= 60
        # ... and, but for a form, the effect is over: Cosmo Memory's blast plays on after he is back in the idle (T391)
        idle = idle + 1 if started and script in (0, 12) and (form or m.u16(EFFECT_THREADS) < 2) else 0
        if form:
            hp_now = sum(m.u32(actor_addr(k) + A_HP) for k in enemies)
            cur = m.read(CURRENT, 8)
            if cur[:4] != last_cur[:4] and cur[2] == me and cur[3] == 0x14:
                attack = int.from_bytes(cur[4:6], "little")
                if 0x70 <= attack <= 0x79:
                    forms.append({"second": round((m.frames - t) / 60, 2), "attack": attack, "limit": attack + FORM_COPY,
                                  "hp_before": hp_prev, "each_before": each_prev,
                                  "status_before": status_prev})
            last_cur = cur
            each = [m.u32(actor_addr(k) + A_HP) for k in enemies]
            if forms:
                forms[-1]["damage"] = forms[-1]["hp_before"] - hp_now
                # per foe: the HP it lost, or "death" when the action left FF7's Death condition on it (Satan Slam)
                forms[-1]["each"] = ["death" if m.u32(actor_addr(k)) & 1 and not b4 & 1 else e0 - e1
                                     for k, e0, e1, b4 in zip(enemies, forms[-1]["each_before"], each, forms[-1]["status_before"])]
            each_prev = each
            status_prev = [m.u32(actor_addr(k)) for k in enemies]
            hp_prev = hp_now
            if idle > 45 and len({f["attack"] for f in forms}) < 2 and len(forms) < FORM_TURNS:
                continue                 # the form's next turn comes after its ATB fills again
        if form and idle <= FORM_IDLE:
            continue
        if idle > 45 and not outcome:  # back in the idle (or the victory) for good: a Snap! that ends the battle
            break                    # (Finishing Touch) leaves the turn open, and the take would run on into another
            # (a Catalogue outcome plays on after his script is back in the idle: wait for the turn to end)
    length = m.frames - t
    def results():
        return (sum(m.u32(actor_addr(k) + A_HP) for k in enemies),
                sum(1 for k in enemies if m.u32(actor_addr(k)) & 1))      # FF7's Death condition (Finishing Touch)
    # A Catalogue outcome's results are read when its turn ends: Game Over and Death Joker end the battle,
    # and the actor records are gone after it. Every other Snap! reads them after the tail, as before.
    if outcome:
        hp1, killed = results()
    party1 = [m.u16(actor_addr(k) + A_HP) for k in mates] if outcome else []
    for _ in range(OUTCOME_TAIL if outcome in ("game-over", "death-joker") else tail):
        m.run(1)
        shoot(m)
    if not outcome:
        hp1, killed = results()
    state1 = party_state()
    take = Take(kept, m.recorded(), m.sample_rate, (hp0, hp1))
    return take, {"action": entry.get("action"), **({k: entry[k] for k in ("symbols", "outcome") if k in entry}),
                  **({"allies_hp": [party0, party1]} if outcome else {}),
                  **({"form_actions": [{k: v for k, v in f.items() if k not in ("hp_before", "each_before", "status_before")}
                                     for f in forms]} if form else {}),
                  "frames": length, "killed": killed, "seconds": round(length / 60, 1),
                  "anim": [{"second": round(i / FPS, 2), "script": s, "slot": a} for i, s, a in anim],
                  "max_hp": [m.u32(actor_addr(k) + A_MAX_HP) for k in enemies],
                  # per foe (battle actor: HP lost), and the action's per-hit target list as the script starts (T407)
                  "each": {str(k): e0 - m.u32(actor_addr(k) + A_HP) for k, e0 in zip(enemies, each0)},
                  "targets": targets,
                  # per foe: (second of the take, animation script) at each change; the flinches are where the hits
                  # are shown (T415: Headliner's cuts are timed to them)
                  "foe_anim": {str(k): [[round(i / FPS, 2), s] for i, s in v] for k, v in foe_anim.items()},
                  "attacker_status": hex(m.u32(actor_addr(me))),     # conditions after the take (0x100: Haste)
                  "party_state": {"before": state0, "after": state1}, **({"prep": prep} if prep else {}),
                  **({"reel_start": reel_start} if char == CHAR["tifa"] else {}),
                  **({"party": party, "party_slot": me} if me else {})}


# -- the mod's Snap!s into a build ----------------------------------------------------------------

def limit_text(mod: Path, patch: limits.Patch, lid: int) -> dict[int, str]:
    """KERNEL section -> the name (18) and help (10) the checkout gives limit `lid` (mod/limits wins over
    mod/text/kernel, as the build does: it refuses both)."""
    from . import textfile
    out = {}
    for sec in (limits.NAMES_SECTION, limits.HELP_SECTION):
        for path in sorted((mod / "text" / "kernel").glob(f"{sec:02d}-*.txt")):
            line = textfile.load(path).get(lid)
            if line is not None:
                out[sec] = line
    for sec, items in limits.text_overrides(patch).items():
        if lid in items:
            out[sec] = items[lid]
    return out


def related_text_ids(key: str, lid: int) -> list[int]:
    """Every name that can appear while the selected Snap performs."""
    if key == "tifa" and 0x95 <= lid <= 0x9B:
        # The chain can include any learned lower-level move.
        return list(range(0x95, lid + 1)) + list(range(0x62, lid - REEL_COPY + 1))
    if key == "vincent" and 0xAD <= lid <= 0xB0:
        offset = 2 * (lid - 0xAD)
        return [lid, 112 + offset, 113 + offset, 0xBE + offset, 0xBF + offset] + ([121, 0xC7] if lid == 0xB0 else [])
    if key == "cait_sith" and lid == 0xAC:
        return [lid, 0xAB, *range(105,112), *range(0xB8,0xBE)]
    return [lid]


def patch_image(img: Path, key: str, slot: str, mod: Path | None = None, log=print) -> dict:
    """This checkout's Snap!s into the disc image `img` (in place): mod/limits' records, slots, growth and
    new-game state, the name and help of the limit in `key`'s `slot`, and the looks of every Snap! (effect
    files and party models made again from the base disc's bytes, `snaps.apply`)."""
    from . import snaps
    from . import text as fftext
    from .disc import Disc
    from .kernel import Kernel, decoded_texts, encode_text_table, uses_references
    mod = mod or config.MOD
    cast = _cast()
    patch = limits.load(mod, cast)
    base = Disc.open(config.base_bin(1))
    d = Disc.open(img, writable=True)
    done: dict = {}
    try:
        k = Kernel(d.read("INIT/KERNEL.BIN"))
        b = limits.Base.from_disc(base, Kernel(base.read("INIT/KERNEL.BIN")))
        problems, _ = limits.validate(patch, b, mod)
        if problems:
            raise ValueError("mod/limits: " + "; ".join(problems))
        blob = limits.apply_table(base.read(limits.LIMIT_FILE), patch)
        if blob != d.read(limits.LIMIT_FILE):
            d.replace(limits.LIMIT_FILE, blob, "snap record: limit records")
        for sec, fn in ((limits.GROWTH, limits.apply_growth), (limits.INIT, limits.apply_init)):
            new = fn(Kernel(base.read("INIT/KERNEL.BIN")).sections[sec].raw, patch)
            if new != k.sections[sec].raw:
                k.replace(sec, new)
        lid = limits.final_slots(patch, b)[key][limits.SLOTS.index(slot)]
        if lid == limits.NONE:
            raise ValueError(f"{key} has no Snap! in {slot}")
        done["limit"] = lid
        done["ff7_slot"] = ff7_slot(b, limits.records(blob)[lid], key, slot)
        done["text"] = {}
        ids = related_text_ids(key, lid)
        for i in ids:                # Elaine's chain names her reel copy (0x62-0x68) in the banner
            for sec, line in limit_text(mod, patch, i).items():
                raw = k.sections[sec].raw
                strings = decoded_texts(raw)
                enc = fftext.encode(line, terminate=False)
                if i < len(strings) and strings[i] != enc:
                    strings[i] = enc
                    k.replace(sec, encode_text_table(strings, references=uses_references(raw)))
                if i == lid:
                    done["text"][sec] = line
        if any(s.changed for s in k.sections):
            d.replace("INIT/KERNEL.BIN", k.build(), "snap record: limit tables and text")
        done["looks"] = snaps.apply(d, mod, cast, patch, base, log=log)
        from . import battlecode         # George's Do the Opposite hooks, for builds made before them
        bad = battlecode.apply(d, log=log)
        if bad:
            raise ValueError("; ".join(bad))
        d.finish()
    finally:
        d.close()
        base.close()
    return done


def ff7_slot(base: limits.Base, record: bytes, key: str, slot: str) -> str:
    """The slot FF7's take uses: `slot`, or, when FF7 leaves it empty (a 1-3), the first of the member's FF7 slots
    whose limit plays the same effect as the mod's `record` (What's the Deal? plays Blade Beam's file: 2-1)."""
    ff7 = limits.slots_of(base.growth, limits.CHARACTERS.index(key))
    if ff7[limits.SLOTS.index(slot)] != limits.NONE:
        return slot
    for s, lid in zip(limits.SLOTS, ff7):
        if lid != limits.NONE and base.table[lid][0x0D] == record[0x0D]:
            return s
    return slot


# -- recording ----------------------------------------------------------------------------------------

def performed_tifa_slot(facts: dict, slot: str) -> bool:
    """The actual body clip must have played; an attack banner is insufficient."""
    slots = ("1-1", "1-2", "2-1", "2-2", "3-1", "3-2", "4-1")
    expected = 44 + slots.index(slot)
    return any(change.get("slot") == expected for change in facts.get("anim", []))


def record(who: str, slot: str, image=None, out: Path | None = None, compare: bool = True, battle: int | None = None,
           mod: Path | None = None, log=print, machine=None, at: tuple[float, ...] | None = None,
           party_slot: int = 0, prep: dict | None = None) -> dict:
    """Record `who`'s Snap! in `slot` (module docstring). Returns the report (also report.json in the folder).
    `party_slot` 1 or 2 puts the caster there, behind fillers (`party_of`), in both takes; the folder gets -p1/-p2."""
    from .emu.boot import Machine
    from .preview import ingame
    from .tasks import channel, git
    t0 = time.time()
    mod = mod or config.MOD
    cast = _cast()
    key = who_key(who, cast)
    slot, outcome = split_slot(slot)
    if outcome and (key, slot) != ("cait_sith", "2-1"):
        raise ValueError("an outcome (2-1:toy-box) is only for Peterman's Catalogue")
    if slot not in limits.SLOTS:
        raise ValueError(f"slot {slot!r}: use {', '.join(limits.SLOTS)}")
    char = CHAR[key]
    battle = BATTLE if battle is None else int(battle)
    name = snap_key(key, slot, cast) + (f"-{outcome}" if outcome else "") + (f"-p{party_slot}" if party_slot else "") \
        + ("-prep" if prep else "")
    src, what = ingame.find_build(image)
    log(f"{name}: the mod on {src} ({what})")
    base = ingame.local_copy(src)
    out = out or folder(name)
    timings = {"copy": round(time.time() - t0, 1)}
    t = time.time()
    after = ingame.clone(base, ingame.try_dir() / f"snap-{name}.bin")
    try:
        patched = patch_image(after, key, slot, mod, log)
        timings["patch"] = round(time.time() - t, 1)
        m = machine or Machine(after.with_suffix(".cue"))
        try:
            t = time.time()
            take, facts = run(m, after, char, slot, battle, log=log, outcome=outcome, party_slot=party_slot, prep=prep)
            reel_start = REEL_START
            if char == CHAR["tifa"]:
                # A stopped reel may MISS. Do not publish a video of Little
                # Kicks as proof of Get Out! Try deterministic input timings,
                # and use the successful timing for the FF7 comparison too.
                for reel_start in range(REEL_START + 2, REEL_START + 34, 2):
                    if performed_tifa_slot(facts, slot):
                        reel_start = facts["reel_start"]
                        break
                    log(f"  {slot} missed its reel; retry at {reel_start} frames")
                    take, facts = run(m, after, char, slot, battle, log=log, reel_start=reel_start,
                                      party_slot=party_slot)
                if not performed_tifa_slot(facts, slot):
                    raise RuntimeError(f"Elaine {slot} never played: all attempted reel timings missed")
            timings["the mod"] = round(time.time() - t, 1)
            ff7 = ff7_facts = None
            if compare:
                t = time.time()
                try:
                    ff7, ff7_facts = run(m, ingame.local_copy(config.base_bin(1)), char, patched.get("ff7_slot", slot),
                                         battle, log=log, reel_start=reel_start, outcome=outcome,
                                         party_slot=party_slot, prep=prep)
                    if char == CHAR["tifa"] and not performed_tifa_slot(ff7_facts, slot):
                        raise RuntimeError(f"FF7 missed the reel for {slot}")
                except Exception as e:          # FF7 has no limit in that slot (a 1-3), or the take failed
                    log(f"  FF7's take failed: {e}")
                    ff7 = ff7_facts = None
                timings["FF7"] = round(time.time() - t, 1)
        finally:
            if machine is None:
                m.close()
    finally:
        for p in (after, after.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    t = time.time()
    lid = patched["limit"]
    other = patched.get("ff7_slot", slot)
    title = (f"{patched['text'].get(limits.NAMES_SECTION, hex(lid)).removeprefix(limits.PREFIX)} "
             f"({name}, limit {lid:#04x}) in battle {battle}: FF7"
             + (f" (its {other}: FF7 has nothing in {slot})" if other != slot else "") + f" and the mod ({channel()})")
    n = len(take.frames)
    if ff7 is not None:
        n = max(n, len(ff7.frames))
    report = {"who": key, "slot": slot, **({"outcome": outcome} if outcome else {}),
              **({"party_slot": party_slot} if party_slot else {}), "key": name, "limit": lid,
              "branch": channel(), "ff7_slot": other,
              "name": patched["text"].get(limits.NAMES_SECTION, "").removeprefix(limits.PREFIX),
              "help": patched["text"].get(limits.HELP_SECTION, "").removeprefix(limits.PREFIX),
              "commit": git("rev-parse", "--short", "HEAD", check=False), "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "build": {"image": str(src), "what": what}, "patched": patched, "battle": battle,
              "sources": snaps_sources(mod, key, slot, cast, lid),
              "enemy_hp": {"mod": list(take.hp), **({"ff7": list(ff7.hp)} if ff7 else {})},
              "mod": facts, **({"ff7": ff7_facts} if ff7_facts else {})}
    report |= write(out, take, ff7, title, at)
    warnings = []
    if take.hp[1] >= take.hp[0] and not facts.get("killed") and outcome not in HARMLESS and not prep:
        warnings.append("the enemy took no damage on the mod (a Snap! that only heals or causes a condition?)")
    if facts["frames"] >= (FORM_MOST if facts.get("form_actions") is not None else MOST):
        warnings.append(f"the action did not end in {MOST} frames: the Snap! may hang")
    timings["pictures"] = round(time.time() - t, 1)
    timings["total"] = round(time.time() - t0, 1)
    report |= {"warnings": warnings, "timings": timings, "folder": str(out),
               "files": [f for f in FILES if (out / f).exists() or f == "report.json"]}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def snaps_sources(mod: Path, key: str, slot: str, cast: dict, lid: int | None = None) -> dict:
    """What a recording of `key`'s Snap! in `slot` is stale against: snaps.sources, and the name and help the
    checkout gives limit `lid` (and Elaine's reel copy, which the banner shows), not the whole KERNEL sections
    (T337: renaming any limit staled every recording). Without `lid`, the sections' files."""
    import hashlib

    from . import snaps
    out = snaps.sources(mod, key, slot, cast)
    if lid is None:
        for sec in (limits.NAMES_SECTION, limits.HELP_SECTION):
            for path in sorted((mod / "text" / "kernel").glob(f"{sec:02d}-*.txt")):
                out[str(path.relative_to(mod.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return out
    patch = limits.load(mod, cast)
    ids = related_text_ids(key, lid)
    for i in ids:
        for sec, line in sorted(limit_text(mod, patch, i).items()):
            out[f"kernel/{sec}/{i}"] = hashlib.sha256(line.encode()).hexdigest()
    return out


def write(out: Path, mod: Take, ff7: Take | None, title: str, at: tuple[float, ...] | None = None) -> dict:
    """The pictures and clips of one recording (as a Cameo's: cameos.write's files); returns facts for the report.
    The two takes start at the confirm and run to their own ends; the shorter is held on its last frame."""
    import tempfile

    from PIL import Image

    from .preview import sheets
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        (out / f).unlink(missing_ok=True)
    n = len(mod.frames) if ff7 is None else max(len(mod.frames), len(ff7.frames))
    pad = lambda fr: fr + [fr[-1]] * (n - len(fr))     # noqa: E731
    mine = pad(mod.frames)
    facts: dict = {"frames": len(mod.frames), "fps": FPS, "seconds": round(len(mod.frames) / FPS, 1)}
    img = cameos._img
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        sheets.write_mp4([sheets.scaled(img(f), 2) for f in mod.frames], out / "mod.mp4", FPS)
        cameos._mux(out / "mod.mp4", mod, tmp)
        ticks = list(range(0, n, int(FPS // 2)))
        rows = []
        if ff7 is not None:
            theirs = pad(ff7.frames)
            sheets.write_mp4([sheets.scaled(img(f), 2) for f in ff7.frames], out / "ff7.mp4", FPS)
            cameos._mux(out / "ff7.mp4", ff7, tmp)
            sheets.write_mp4([sheets.beside(sheets.label(sheets.scaled(img(a), 2), "FF7", 18),
                                            sheets.label(sheets.scaled(img(b), 2), "the mod", 18))
                              for a, b in zip(theirs, mine)], out / "compare.mp4", FPS)
            cameos._mux(out / "compare.mp4", mod, tmp)
        picks = sorted({min(int(round(x * FPS)), len(mod.frames) - 1) for x in at}) if at else []
        if not picks:
            step = max(1, len(mod.frames) // 4)
            picks = list(range(step // 2, len(mod.frames), step))[:4]
        facts["moments"] = [round(i / FPS, 2) for i in picks]
        pairs = []
        for i in picks:
            pic = sheets.scaled(img(mine[i]), 2)
            if ff7 is not None:
                pic = sheets.beside(sheets.scaled(img(pad(ff7.frames)[i]), 2), pic)
            pairs.append(sheets.label(pic, f"{i / FPS:.1f} s after the confirm" + (": FF7 | the mod" if ff7 else ""), 13))
        if pairs:
            sheets.label(sheets.stack(*pairs, pad=6), title, 14).save(out / "pairs.png")
        for a in range(0, len(ticks), 8):
            part = ticks[a:a + 8]
            names = [f"{i / FPS:.1f} s" for i in part]
            if ff7 is not None:
                rows.append(sheets.label(sheets.grid([img(pad(ff7.frames)[i]).resize((160, 120), Image.BILINEAR)
                                                      for i in part], 8, names), "FF7", 11))
            rows.append(sheets.label(sheets.grid([img(mine[i]).resize((160, 120), Image.BILINEAR) for i in part], 8,
                                                 None if ff7 is not None else names), "the mod", 11))
        sheets.label(sheets.stack(*rows, pad=3), title, 13).save(out / "sheet.png")
    return facts


# -- what the studio lists ----------------------------------------------------------------------------

def recordings(key: str | None = None) -> list[dict]:
    """Every recording under out/<branch>/snaps/, newest first: its report plus the branch and files."""
    out = []
    if not config.OUT.is_dir():
        return out
    for path in config.OUT.glob(f"*/snaps/{key or '*'}/report.json"):
        try:
            r = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        r["branch"] = path.parents[2].name
        r["files"] = [f for f in FILES if (path.parent / f).exists()]
        out.append(r)
    out.sort(key=lambda r: r.get("recorded", ""), reverse=True)
    return out


def stale(report: dict, mod: Path | None = None) -> bool:
    try:
        return snaps_sources(mod or config.MOD, report["who"], report["slot"], _cast(),
                             report.get("limit")) != report.get("sources")
    except (KeyError, ValueError, OSError):
        return False


def prune(log=print) -> list[Path]:
    """Delete task branches' recordings (out/task-*/snaps/<key>/) that main has one at least as new of."""
    main = {r["key"]: r.get("recorded", "") for r in recordings() if r["branch"] == "main"}
    gone = []
    for path in sorted(config.OUT.glob("task-*/snaps/*/report.json")):
        try:
            r = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if main.get(r.get("key"), "") >= r.get("recorded", "~"):
            shutil.rmtree(path.parent)
            gone.append(path.parent)
            log(f"removed {path.parent}")
    return gone


def slots_of(key: str, mod: Path | None = None) -> list[str]:
    """The slots `key` has a Snap! in (this checkout's mod/limits on the base disc's tables)."""
    from .disc import Disc
    from .kernel import Kernel
    d = Disc.open(config.base_bin(1))
    try:
        b = limits.Base.from_disc(d, Kernel(d.read("INIT/KERNEL.BIN")))
    finally:
        d.close()
    ids = limits.final_slots(limits.load(mod or config.MOD, _cast()), b)[key]
    return [s for s, lid in zip(limits.SLOTS, ids) if lid != limits.NONE]


def cli(args) -> None:
    import sys

    from .emu.boot import Machine
    from .preview import ingame
    if getattr(args, "prune", False):
        print(f"{len(prune())} task-branch recordings removed (main has newer ones)")
        if not args.record:
            return
    if not args.record:
        sys.exit("fs7 limits record WHO [SLOT ...]: name a party member (jerry, george, 0-8) and slots (1-1 ...; "
                 "none: every slot they have a Snap! in)")
    who, *wanted = args.record
    try:
        key = who_key(who)
    except KeyError as e:
        sys.exit(f"fs7 limits record: {e.args[0]}")
    wanted = wanted or slots_of(key)
    party_slot = getattr(args, "party_slot", None) or 0
    m = Machine(ingame.local_copy(config.base_bin(1)).with_suffix(".cue"))
    try:
        for slot in wanted:
            try:
                rep = record(key, slot, args.image,
                             (Path(args.out) / (snap_key(key, split_slot(slot)[0]) + slot.partition(":")[1].replace(":", "-")
                                                + slot.partition(":")[2] + (f"-p{party_slot}" if party_slot else "")))
                             if args.out else None,
                             not args.no_compare, args.battle, machine=m,
                             at=tuple(float(x) for x in (args.moments or "").split(",") if x) or None,
                             party_slot=party_slot)
            except (KeyError, ValueError, FileNotFoundError) as e:
                sys.exit(f"fs7 limits record: {e.args[0] if isinstance(e, KeyError) else e}")
            hp = rep["enemy_hp"]
            print(f"{rep['key']} {rep['name']!r} (limit {rep['limit']:#04x}): {rep['seconds']} s in battle {rep['battle']}; "
                  f"enemy HP {hp['mod'][0]} -> {hp['mod'][1]}"
                  + (f" (FF7: {hp['ff7'][0]} -> {hp['ff7'][1]})" if "ff7" in hp else "")
                  + f"; per foe {rep['mod'].get('each')}" + (f", FF7 {rep['ff7'].get('each')}" if "ff7" in rep else ""))
            for w in rep["warnings"]:
                print(f"  WARNING: {w}")
            print(f"  {rep['folder']}: {', '.join(rep['files'])}")
            if rep["mod"]["frames"] >= (FORM_MOST if rep["mod"].get("form_actions") is not None else MOST):
                sys.exit("fs7 limits record: saved the failed take; the action did not finish")
    finally:
        m.close()


# -- Double Dip (T388): the Snap!, then what it does to Kramer's next action --------------------------------------

DIP_FLAGS = 0x800D2500      # in battle: Double Dip's flag, a byte per party slot (BATTLE.X; docs/LIMITS.md "Double Dip")
POTION, PHOENIX = 0, 7       # item ids
DIP_HP = 200                 # Kramer's HP before the Potion, so its two heals show
DRAW_BLEND, DRAW_RGB = 0x801518F8, 0x8015190C   # + 0xB9C k: a fighter's tint (blend u16, R G B; docs/FORMATS.md)
BATTLE_ITEMS = 0x801671B8    # in battle: the item list the menu takes from, 6 bytes each (u16 id, u8 quantity, ...)


def double_dip(out: Path | None = None, image=None, battle: int = BATTLE, log=print, only=()) -> dict:
    """T388's proof: one session on a clone of the newest build with this checkout's Snap!s, Kramer at Snap! level
    3 with a full gauge before each battle; one take per battle:

    1. `potion`: Double Dip, then a Potion on himself at DIP_HP: two heals, one Potion gone, the flag spent; then an
       Attack hits once (the flag clears after one action);
    2. `attack`: Double Dip, a Poison tick (an engine action with Kramer as its actor: the flag stays), then an
       Attack: two hits;
    3. `carry`: Double Dip, then the battle is won with the flag still on;
    4. `next`: the next battle (gauge empty) starts without the flag, and an Attack hits once;
    5. `ko`: Jerry first and Kramer second (the Snap! must flag Kramer, not party slot 0); Double Dip, the foes
       knock Kramer out, Jerry's Phoenix Down, then Kramer's Attack hits once;
    6. `kill`: both foes at 1 HP: Double Dip, then an Attack kills the first; what the copy does with a dead target;
    7. `last`: one foe left, at 1 HP: Double Dip, then an Attack kills it with the copy still queued: the battle must
       end in a win;
    8. `tint` (T390): Poison on Kramer, Double Dip: his tint turns chip gold over the green; the doubled Attack: back
       to Poison's green (tint-*.png: stills as the colour changes);
    9. `magic` (T390): with Jerry's first magic materia, Double Dip, then a spell: two casts, the MP paid once.

    Each take (mod.mp4, sheet.png) goes to out/<take>/; report.json lists every action that started (actor,
    command, priority), every HP change and the flag and Potion count at each (events after a battle is won read
    memory the field has taken back: ignore them). `python -m fs7.snaprec double-dip [out|-] [take ...]`."""
    from . import scenario
    from .emu.boot import Machine
    from .preview import ingame
    from .tasks import channel, git
    out = out or config.OUT / channel() / "double-dip-proof"     # not under snaps/: not a Snap! recording
    key, slot, char = "yuffie", "3-1", CHAR["yuffie"]
    src, what = ingame.find_build(image)
    log(f"double dip: the mod on {src} ({what})")
    img = ingame.clone(ingame.local_copy(src), ingame.try_dir() / "snap-double-dip.bin")
    report: dict = {"build": {"image": str(src), "what": what}, "branch": channel(), "battle": battle,
                    "commit": git("rev-parse", "--short", "HEAD", check=False),
                    "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "takes": {}}
    try:
        report["patched"] = patch_image(img, key, slot, log=log)
        m = Machine(img.with_suffix(".cue"))
        try:
            scenario.reach_start(m, img.with_suffix(".cue"), {"from": "opening", "warp": "MD1_1"}, log=log)
            m.run(30)
            for name in only or ("potion", "attack", "carry", "next", "ko", "tint", "magic", "kill", "last"):
                report["takes"][name] = _dip_take(m, name, out / name, battle, char, slot, log)
                out.mkdir(parents=True, exist_ok=True)              # after each take: a later failure keeps it
                (out / "report.json").write_text(json.dumps(report, indent=1))
        finally:
            m.close()
    finally:
        for p in (img, img.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def _dip_take(m, name: str, out: Path, battle: int, char: int, slot: str, log=print) -> dict:
    from .emu import savemap as SM
    from .emu.battle import A_HP, A_MP, CURRENT, Battle, actor_addr
    ally = 0                                                    # Jerry
    party = [ally, char] if name == "ko" else [char]
    me = party.index(char)                                      # Kramer's actor (= party slot)
    setup(m, char, slot, allies=(ally,) if name == "ko" else ())
    vals = {"limit_gauge": 0} if name == "next" else {}
    chars = {char: SM.CharSetup(char, vals)} if vals else {}
    if name == "magic":                                         # Jerry's first magic materia, for a Magic row
        mat = [x for x in struct.unpack("<8I", m.read(SM.record(ally) + SM.WEAPON_MATERIA, 32))
               if x != SM.EMPTY_MATERIA][:1]
        chars = {char: SM.CharSetup(char, {}, weapon_materia=mat)}
    SM.apply(m, SM.Setup(party=party, items=[(POTION, 5), (PHOENIX, 3)], chars=chars))
    b = Battle(m).start(battle)
    b.freeze_enemies()
    enemies = sorted(b.enemies())
    for k in enemies:
        m.poke(actor_addr(k) + A_HP, struct.pack("<II", TOUGH, TOUGH))
    if name == "last":
        b.kill()                                                # the second foe gone before Kramer acts
        m.poke(actor_addr(enemies[0]) + A_HP, struct.pack("<I", 1))
        m.poke(actor_addr(enemies[0]), struct.pack("<I", m.u32(actor_addr(enemies[0])) & ~1))
    m.run(150)
    kept: list[np.ndarray] = []
    events: list[dict] = []
    watched = sorted({*range(len(party)), *enemies})
    state = {"cur": m.read(CURRENT, 8), "hp": {k: m.u32(actor_addr(k) + A_HP) for k in watched},
             "flag": bool(m.u8(DIP_FLAGS + me)), "n": 0, "on": True, "tint": None}
    stills: list[tuple[str, np.ndarray]] = []

    def potions() -> int:
        raw = m.read(BATTLE_ITEMS, 6 * 128)
        return sum(raw[6 * i + 2] for i in range(128) if struct.unpack_from("<H", raw, 6 * i)[0] == POTION)

    def tint() -> list[int]:
        """Kramer's draw-record tint: the blend (0, 0x800 half over) and R, G, B (docs/FORMATS.md "Petrify's colour")."""
        return [m.u16(DRAW_BLEND + 0xB9C * me), *m.read(DRAW_RGB + 0xB9C * me, 3)]

    def note(what: str, **kw) -> None:
        e = {"second": round(len(kept) / FPS, 2), "what": what, "flag": bool(m.u8(DIP_FLAGS + me)),
             "potions": potions(), "kramer_hp": m.u32(actor_addr(me) + A_HP),
             "kramer_mp": m.u16(actor_addr(me) + A_MP), "tint": tint(), **kw}
        events.append(e)
        log(f"  {name} {e['second']:6.2f} s  {what} {kw or ''} flag={e['flag']} potions={e['potions']} "
            f"kramer={e['kramer_hp']} mp={e['kramer_mp']} tint={e['tint']}")

    def hook(mm) -> None:
        if not state["on"] or not b.in_battle():
            return
        if state["n"] % EVERY == 0 and mm.frame is not None:
            kept.append(cameos.same_size(mm.frame, kept[0].shape if kept else cameos.SIZE))
        state["n"] += 1
        cur = mm.read(CURRENT, 8)
        if cur != state["cur"]:
            state["cur"] = cur
            note("action starts", actor=cur[2], command=cur[3], priority=cur[0],
                 targets=struct.unpack_from("<H", cur, 6)[0])
        for k, hp in state["hp"].items():
            now = mm.u32(actor_addr(k) + A_HP)
            if now != hp:
                state["hp"][k] = now
                note("hp", actor=k, before=hp, after=now, change=now - hp)
        flag = bool(mm.u8(DIP_FLAGS + me))
        if flag != state["flag"]:
            state["flag"] = flag
            note("flag on" if flag else "flag off")
        t = tint()[1:]                                          # the colour (FF7 pulses the blend)
        if t != state["tint"]:
            state["tint"] = t
            note("tint")
            state["still"] = (len(kept), t)
        if state.get("still") and len(kept) - state["still"][0] == 20 and mm.frame is not None:
            stills.append((f"{state['still'][1]}", cameos.same_size(mm.frame, cameos.SIZE)))
            state["still"] = None

    def act(command: str, what=None, target=None, who: int = me, settle: int = 420) -> None:
        b.wait_turn(who)
        note(f"choose {command}", who=who, item=what, target=target)
        b.act(command, what, target, who, wait=False)
        m.run(settle)

    m.hooks.append(hook)
    m.record()
    try:
        note("battle on screen")
        if name == "tint":                                      # Poison's green first: the gold goes over it
            b.inflict(me, "poison")
            note("Poison on Kramer before the Snap!")
            m.run(60)
        if name != "next":
            act("limit", 0, None, settle=900)
        if name == "potion":
            m.poke(actor_addr(me) + A_HP, struct.pack("<I", DIP_HP))
            m.run(2)
            act("item", POTION, me, settle=700)
            act("attack", None, enemies[0])
        elif name == "attack":
            # an engine action with Kramer as its actor (Poison's tick) must not spend the flag
            hp = m.u32(actor_addr(me) + A_HP)
            b.inflict(me, "poison")
            note("Poison on Kramer")
            m.run_until(lambda: m.u32(actor_addr(me) + A_HP) < hp, 3000, what="a Poison tick")
            m.run(30)
            b.clear(me, "poison")
            note("Poison ticked and cleared")
            act("attack", None, enemies[0], settle=700)
        elif name == "next":
            act("attack", None, enemies[0], settle=700)
        elif name == "kill":
            for k in enemies:
                m.poke(actor_addr(k) + A_HP, struct.pack("<I", 1))
            m.run(2)
            act("attack", None, enemies[0], settle=420)
            note("after the kill", enemies_hp=[m.u32(actor_addr(k) + A_HP) for k in enemies])
        elif name == "last":
            act("attack", None, enemies[0], settle=0)
            t0 = m.frames
            while b.in_battle() and m.frames - t0 < 1500:
                m.run(1)
            note("the battle", ended=not b.in_battle(), frames=m.frames - t0)
        elif name == "carry":
            note("winning with the flag on")
        elif name == "tint":
            # the cue between turns (T390): chip gold while dipped, over Poison's green; Poison's green back after
            m.run(240)
            note("dipped, waiting")
            act("attack", None, enemies[0], settle=700)
            m.run(120)
            note("after the doubled Attack")
            b.clear(me, "poison")
        elif name == "magic":
            # Magic doubled: two casts, the MP paid once (the copy runs at priority 3: no MP, 0x800A7E78)
            grid = SM.read_cache(m, me)["magic"]
            spell = min(grid)
            note("magic", spell=spell, mp=m.u16(actor_addr(me) + A_MP))
            act("magic", spell, enemies[0], settle=900)
            note("after the Magic", mp=m.u16(actor_addr(me) + A_MP))

        elif name == "ko":
            m.poke(actor_addr(me) + A_HP, struct.pack("<I", 1))
            b.release()
            m.run_until(lambda: m.u32(actor_addr(me)) & 1, 3000, what="Kramer knocked out")
            b.freeze_enemies()
            m.run(240)
            note("Kramer is out")
            act("item", PHOENIX, me, who=ally, settle=700)
            act("attack", None, enemies[0], settle=700)
        state["on"] = False
        pcm = m.recorded()
        result = b.finish(kill=b.in_battle())                    # through the victory and spoils to the field
        m.run(120)
    finally:
        if hook in m.hooks:
            m.hooks.remove(hook)
    facts = write(out, Take(kept, pcm, m.sample_rate, (0, 0)), None,
                  f"Double Dip proof: {name} (battle {battle})",
                  tuple(e["second"] for e in events if e["what"] == "hp")[:4] or None)
    for k, (label, img) in enumerate(stills):                  # the tint as it changed (20 kept frames after)
        from PIL import Image
        Image.fromarray(img).save(out / f"tint-{k}.png")
        facts.setdefault("stills", []).append({"file": f"tint-{k}.png", "tint": label})
    return {"folder": str(out), **facts, "kramer_actor": me, "result": result, "events": events}


# -- Foe poses (T414): The Entrance flattens the foes, Rotisserie turns them on the spit ----------------------------

POSE_TAKES = ("snap", "one-dies", "all-die")
DRAW_REC = 0x801518E0        # + 0xB9C k: a fighter's draw record (+0xA scale, +0x164 rotation x, y, z)
AXIS_REC = 0x80151200        # + 0x74 k: +0xC u16 flags (0x20: per-axis scale, FF7's death fade), +0x38 s16 x, y, z


def _pose_fields(m, k: int) -> dict:
    d = DRAW_REC + 0xB9C * k
    a = AXIS_REC + 0x74 * k
    return {"rotation": list(struct.unpack("<3h", m.read(d + 0x164, 6))), "scale": m.u16(d + 0xA),
            "axis_flag": bool(m.u16(a + 0xC) & 0x20), "axis_scale": list(struct.unpack("<3h", m.read(a + 0x38, 6))),
            "position": list(struct.unpack("<3h", m.read(d + 0x16C, 6)))}


def poses(who: str, slot: str, out: Path | None = None, image=None, battle: int = BATTLE, log=print,
          only=()) -> dict:
    """T414's proof for a Snap! that poses the foes (fs7.battlecode "Foe poses"): one session on a clone of the newest
    build with this checkout's Snap!s, the caster alone at the Snap!'s level, one take per battle:

    1. `snap`: tough foes (TOUGH HP): the Snap!, then the foes act (an enemy turn) and the caster attacks: the foes are
       drawn as FF7 has them again, their rotation, scale and per-axis scales as before the Snap!;
    2. `one-dies`: the first foe at 1 HP, the others tough: it dies mid-Snap! (FF7 applies the damage when the action
       starts), the others pose and come back; the battle goes on (a foe's turn, an Attack);
    3. `all-die`: every foe at 1 HP: the Snap! wins the battle inside the pose's time; then the next battle starts with
       no pose (the engine's state is BATTLE.X's own bytes, loaded fresh).

    Each take (mod.mp4, sheet.png) goes to out/<take>/; report.json lists every pose start and end (actor, mode,
    second), each foe's draw fields before and after, the engine's state after, and the battle's result.
    `python -m fs7.snaprec poses WHO SLOT [BATTLE] [OUT|-] [take ...]`."""
    from . import scenario
    from .emu.boot import Machine
    from .preview import ingame
    from .tasks import channel, git
    cast = _cast()
    key = who_key(who, cast)
    name = snap_key(key, slot, cast)
    out = out or config.OUT / channel() / "poses-proof" / f"{name}-{battle}"
    char = CHAR[key]
    src, what = ingame.find_build(image)
    log(f"poses {name}: the mod on {src} ({what})")
    img = ingame.clone(ingame.local_copy(src), ingame.try_dir() / f"snap-poses-{name}.bin")
    report: dict = {"who": key, "slot": slot, "build": {"image": str(src), "what": what}, "branch": channel(),
                    "battle": battle, "commit": git("rev-parse", "--short", "HEAD", check=False),
                    "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "takes": {}}
    try:
        report["patched"] = patch_image(img, key, slot, log=log)
        m = Machine(img.with_suffix(".cue"))
        try:
            scenario.reach_start(m, img.with_suffix(".cue"), {"from": "opening", "warp": "MD1_1"}, log=log)
            m.run(30)
            for take in only or POSE_TAKES:
                report["takes"][take] = _pose_take(m, take, out / take, battle, char, slot, log,
                                                   img.with_suffix(".cue"))
                out.mkdir(parents=True, exist_ok=True)
                (out / "report.json").write_text(json.dumps(report, indent=1))
        finally:
            m.close()
    finally:
        for p in (img, img.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    report["ok"] = all(t.get("ok") for t in report["takes"].values())
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def _back_in_field(m, image: Path, log=print) -> str:
    """After a battle: wait for the field to run again; if it does not (seen after some wins: the map still loading
    after 1,000 frames), start again from the scenario cache. Returns which."""
    from . import scenario
    try:
        m.wait_field(limit=4000)
        m.field_loop()
        m.run(30)
        return "field"
    except Exception as e:                       # noqa: BLE001
        log(f"  the field did not come back ({e}); from the scenario cache")
        scenario.reach_start(m, image, {"from": "opening", "warp": "MD1_1"}, log=log)
        m.run(30)
        return "cache"


def _pose_take(m, name: str, out: Path, battle: int, char: int, slot: str, log=print, image: Path | None = None) -> dict:
    from . import battlecode as BC
    from .emu import ram as R
    from .emu.battle import A_HP, CURRENT, Battle, actor_addr
    n = int(slot.split("-")[1])
    try:
        setup(m, char, slot)
    except Exception as e:                       # noqa: BLE001  (the last take's battle left the field loading)
        log(f"  setup failed ({e}); from the scenario cache")
        _back_in_field(m, image, log) if image else None
        setup(m, char, slot)
    b = Battle(m).start(battle)
    b.freeze_enemies()
    enemies = sorted(b.enemies())
    for i, k in enumerate(enemies):
        low = name == "all-die" or (name == "one-dies" and i == 0)
        m.poke(actor_addr(k) + A_HP, struct.pack("<II", 1, 1) if low else struct.pack("<II", TOUGH, TOUGH))
    m.run(150)
    kept: list[np.ndarray] = []
    events: list[dict] = []
    state = {"on": True, "n": 0, "modes": {k: 0 for k in enemies}, "cur": m.read(CURRENT, 8)}
    before = {k: _pose_fields(m, k) for k in enemies}

    def mode(mm, k: int) -> int:
        return mm.u8(BC.POSE_STATE + 16 * k)

    def note(what: str, **kw) -> None:
        e = {"second": round(len(kept) / FPS, 2), "what": what, **kw}
        events.append(e)
        log(f"  {name} {e['second']:6.2f} s  {what} {kw or ''}")

    def hook(mm) -> None:
        if not state["on"] or not b.in_battle():
            return
        if state["n"] % EVERY == 0 and mm.frame is not None:
            kept.append(cameos.same_size(mm.frame, kept[0].shape if kept else cameos.SIZE))
        state["n"] += 1
        if state.get("won"):                    # the victory's overlays reuse BATTLE.X's bytes: no pose state to read
            return
        for k in enemies:
            v = mode(mm, k)
            if v != state["modes"][k]:
                state["modes"][k] = v
                note("pose" if v else "pose over", actor=k, mode=v, hp=mm.u32(actor_addr(k) + A_HP),
                     dead=bool(mm.u32(actor_addr(k)) & 1))
        cur = mm.read(CURRENT, 8)
        if cur != state["cur"]:
            state["cur"] = cur
            note("action starts", actor=cur[2], command=cur[3])

    m.hooks.append(hook)
    m.record()
    result = None
    try:
        note("battle on screen", hp=[m.u32(actor_addr(k) + A_HP) for k in enemies])
        b.wait_turn(0)
        b.act("limit", n - 1, enemies[0], 0, wait=False)
        t = m.frames
        started = idle = 0
        while m.frames - t < MOST and b.in_battle():
            m.run(1)
            script = m.u8(R.ANIM_SCRIPT)
            started |= script >= 60
            busy = any(mode(m, k) for k in enemies) or m.u16(EFFECT_THREADS) >= 2
            idle = idle + 1 if started and script in (0, 12) and not busy else 0
            if idle > 45:
                break
        note("the Snap! is over", frames=m.frames - t, in_battle=b.in_battle(),
             modes=[mode(m, k) for k in enemies], hp=[m.u32(actor_addr(k) + A_HP) for k in enemies])
        after = {k: _pose_fields(m, k) for k in enemies} if b.in_battle() else {}
        alive = [k for k in enemies if b.in_battle() and not m.u32(actor_addr(k)) & 1]
        state["won"] = not alive
        if b.in_battle():
            b.release()
            t = m.frames
            m.run_until(lambda: m.read(CURRENT, 8)[2] >= 4 or not b.in_battle(), 3000, what="a foe's turn")
            note("a foe acts", actor=m.read(CURRENT, 8)[2])
            m.run(300)
            if b.in_battle():
                b.freeze_enemies()
                b.act("attack", None, alive[0] if alive else None, 0, wait=False)
                m.run(420)
                note("after the Attack", hp=[m.u32(actor_addr(k) + A_HP) for k in enemies])
            later = {k: _pose_fields(m, k) for k in alive}
        else:
            later = {}
        state["on"] = False
        pcm = m.recorded()
        same = {str(k): {f: (before[k][f], after[k][f]) for f in ("rotation", "scale", "axis_flag", "axis_scale")
                         if before[k][f] != after[k][f]} for k in alive if k in after}
        result = b.finish(kill=b.in_battle())
        back = _back_in_field(m, image, log) if image else None
        nxt = None
        if name == "all-die":                    # the next battle: no pose left over
            setup(m, char, slot)
            b2 = Battle(m).start(battle)
            m.run(150)
            nxt = {"state": m.read(BC.POSE_STATE, 160).hex(), "cue": m.u8(BC.POSE_CUE),
                   "fields": {str(k): _pose_fields(m, k) for k in sorted(b2.enemies())}}
            from PIL import Image
            out.mkdir(parents=True, exist_ok=True)
            if m.frame is not None:
                Image.fromarray(cameos.same_size(m.frame, cameos.SIZE)).save(out / "next-battle.png")
            b2.finish(kill=True)
            nxt["after"] = _back_in_field(m, image, log) if image else None
    finally:
        if hook in m.hooks:
            m.hooks.remove(hook)
    posed = sorted({e["actor"] for e in events if e["what"] == "pose"})
    ok = bool(posed) and all(not v for v in same.values()) and \
        all(not any(mode for mode in [state["modes"][k]]) for k in enemies) and \
        (nxt is None or (not any(bytes.fromhex(nxt["state"])) and not nxt["cue"]))
    facts = write(out, Take(kept, pcm, m.sample_rate, (0, 0)), None, f"Foe poses proof: {name} (battle {battle})",
                  tuple(e["second"] for e in events if e["what"] in ("pose", "pose over"))[:4] or None)
    return {"folder": str(out), **facts, "ok": ok, "posed": posed, "result": result, "back": back, "changed_after": same,
            "before": {str(k): v for k, v in before.items()}, "after": {str(k): v for k, v in after.items()},
            "later": {str(k): v for k, v in later.items()}, "next_battle": nxt, "events": events}


# -- Do the Opposite: the state after the Snap! (T386) ------------------------------------------------------

def opposite(out: Path | None = None, image=None, battle: int = BATTLE, death: bool = True, log=print) -> dict:
    """George's 4-1 Do the Opposite, then the same battle and the next, recorded whole: the proof that the state
    works (docs/LIMITS.md "Do the Opposite"). Party: Jerry in slot 0, George in slot 1 (the caster in a slot other
    than 0), George with Jerry's first magic materia so his command menu has a row below Attack. In battle A:
    George uses the Snap!; Jerry presses Down then Up on his menu (normal); Jerry attacks; George presses Down then
    Up (flipped: Down goes up); George attacks (x8); with `death`, George is knocked out by the MPs and revived with
    a Phoenix Down (the state is gone after it); the battle is won. In battle B: George's menu and attack again
    (normal, the number without the state). Writes mod.mp4, sheet.png, proof.png (labelled stills) and
    report.json to out/<branch>/snaps/george-4-1-opposite/."""
    from . import battlecode, scenario
    from .emu import ram as R
    from .emu import savemap as SM
    from .emu.battle import A_HP, CURSOR_STRIDE, CURSORS, MENU, MENU_TARGET, Battle, actor_addr
    from .emu.boot import Machine
    from .preview import ingame, sheets
    GEORGE, JERRY = CHAR["barret"], CHAR["cloud"]
    party = [JERRY, GEORGE]
    g, j = party.index(GEORGE), party.index(JERRY)
    out = out or folder("george-4-1-opposite")
    out.mkdir(parents=True, exist_ok=True)
    src, what = ingame.find_build(image)
    after = ingame.clone(ingame.local_copy(src), ingame.try_dir() / "snap-opposite.bin")
    patched = patch_image(after, "barret", "4-1", log=log)
    m = Machine(after.with_suffix(".cue"))
    events: list[dict] = []
    frames: list[np.ndarray] = []
    stills: list[tuple[str, np.ndarray]] = []

    def status(k):
        return m.u32(actor_addr(k))

    def row(slot):
        return m.u8(CURSORS["command"] + CURSOR_STRIDE * slot + 9)

    def hp(k):
        return m.u32(actor_addr(k) + A_HP)

    def note(**kw):
        kw["second"] = round(len(frames) / FPS, 2)
        events.append(kw)
        log(f"  {kw}")

    def still(label):
        stills.append((label, cameos.same_size(m.frame, cameos.SIZE)))

    def cap(mm):
        if mm.frames % EVERY == 0 and mm.frame is not None:
            frames.append(cameos.same_size(mm.frame, cameos.SIZE))

    def presses(slot, who):
        m.run(20)
        r0 = row(slot)
        still(f"{who}'s menu: cursor on row {r0}")
        m.tap("down", 4, 30)
        r1 = row(slot)
        still(f"{who}: Down pressed -> row {r1}")
        m.tap("up", 4, 30)
        r2 = row(slot)
        return [r0, r1, r2]

    def state(k):
        s = status(k)
        return {"status": hex(s), "opposite": bool(s & battlecode.OPPOSITE), "haste": bool(s & 0x100),
                "barrier": bool(s & 0x10000), "death": bool(s & 1)}

    def fight():
        b = Battle(m).start(battle)
        b.freeze_enemies()
        for k in sorted(b.enemies()):
            m.poke(actor_addr(k) + A_HP, struct.pack("<II", TOUGH, TOUGH))
        m.run(150)
        return b

    def hit(b, slot, who, tries: int = 4):
        """Attack the first enemy (cursor driven by rows read back, so it works flipped); a Miss is tried again on
        the next turn. Returns the damage."""
        e = sorted(b.enemies())[0]
        for attempt in range(tries):
            if attempt:
                b.wait_turn(slot)
                m.run(20)
            h0 = hp(e)
            for _ in range(8):               # back to Attack (row 0) whichever way the pad goes
                if row(slot) == 0:
                    break
                m.tap("down", 4, 20)
            m.tap("circle", 4, 2)
            m.run_until(lambda: m.u16(MENU) == 0, 240, what="target menu")
            m.run(20)
            if attempt == 0:                 # Left and back in the target menu: which way does the cursor go?
                t0 = m.u8(MENU_TARGET)
                m.tap("left", 4, 24)
                t1 = m.u8(MENU_TARGET)
                still(f"{who}: target menu, Left pressed: actor {t0} -> {t1}")
                m.tap("right", 4, 24)
                note(ev=f"{who}'s target cursor", pressed="left, right", targets=[t0, t1, m.u8(MENU_TARGET)],
                     points=[list(b.target_point(t)) for t in (t0, t1)])
                for _ in range(8):           # back on the first enemy
                    if m.u8(MENU_TARGET) == e:
                        break
                    m.tap("right" if m.u8(MENU_TARGET) != e else "left", 4, 24)
            m.tap("circle", 4, 2)
            m.run_until(lambda: b.actor(slot).atb != 0xFFFF or hp(e) != h0, 3000, what=f"{who}'s attack")
            m.run_until(lambda: hp(e) != h0 or b.actor(slot).atb != 0xFFFF, 600, what=f"{who}'s attack")
            m.run(40)
            if hp(e) != h0:
                still(f"{who}'s Attack: {h0 - hp(e)} damage")
                m.run(60)
                return h0 - hp(e)
            note(ev=f"{who}'s attack missed")
        return 0

    try:
        scenario.reach_start(m, after.with_suffix(".cue"), {"from": "opening", "warp": "MD1_1"}, log=log)
        m.run(30)
        learned = int.from_bytes(m.read(SM.record(GEORGE) + SM.REC["learned"][0], 2), "little") | 1 << 9
        mat = [x for x in struct.unpack("<8I", m.read(SM.record(JERRY) + SM.WEAPON_MATERIA, 32))
               if x != SM.EMPTY_MATERIA][:1]
        SM.apply(m, SM.Setup(party=party, items=[(0, 9), (7, 9)], chars={
            GEORGE: SM.CharSetup(GEORGE, {"limit_level": 4, "limit_gauge": 255, "learned": learned, "hp": 999,
                                          "base_hp": 999, "max_hp": 999}, weapon_materia=mat),
            JERRY: SM.CharSetup(JERRY, {"hp": 999, "base_hp": 999, "max_hp": 999, "limit_gauge": 0})}))
        m.hooks.append(cap)
        m.record()
        b = fight()
        note(ev="battle A", george=state(g), jerry=state(j))
        b.wait_turn(g)
        b.act("limit", 0, None, g, wait=False)
        note(ev="Do the Opposite confirmed")
        script = lambda: m.u8(R.ANIM_SCRIPT + 0xB9C * g)      # noqa: E731
        m.run_until(lambda: script() >= 60, 600, what="the Snap!'s script")
        idle = 0
        while idle < 45:
            m.run(1)
            idle = idle + 1 if script() < 60 else 0
        m.run(30)
        still("after the Snap!: George pink (Opposite)")
        note(ev="Snap! done", george=state(g), jerry=state(j))
        b.wait_turn(j)
        note(ev="Jerry's menu", pressed="down, up", rows=presses(j, "Jerry"))
        note(ev="Jerry's attack", damage=hit(b, j, "Jerry"))
        b.wait_turn(g)
        note(ev="George's menu (Opposite)", pressed="down, up", rows=presses(g, "George (Opposite)"))
        note(ev="George's attack (Opposite)", damage=hit(b, g, "George (Opposite)"), george=state(g))
        if death:
            b.release()
            m.poke(actor_addr(g) + A_HP, struct.pack("<I", 1))
            m.run_until(lambda: status(g) & 1, 6000, what="George knocked out")
            m.run(60)
            note(ev="George knocked out", george=state(g))
            b.freeze_enemies()
            b.item(7, target=g, who=j)
            note(ev="George revived (Phoenix Down)", george=state(g), hp=hp(g))
            still("George revived: not pink, no longer Opposite")
        b.finish()
        note(ev="battle A won")
        m.run(60)
        b = fight()
        still("next battle: George normal colour")
        note(ev="battle B", george=state(g))
        b.wait_turn(g)
        note(ev="George's menu (battle B)", pressed="down, up", rows=presses(g, "George (next battle)"))
        note(ev="George's attack (battle B)", damage=hit(b, g, "George (next battle)"))
        ok = True
    except Exception as e:
        note(ev="FAILED", error=str(e)[:400])
        ok = False
    finally:
        pcm = m.recorded() if m.recording is not None else np.zeros((0, 2), np.int16)
        rate = m.sample_rate
        m.close()
        for p in (after, after.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    take = Take(frames, pcm, rate, (0, 0))
    title = "Do the Opposite (george-4-1): the state in the same battle and the next"
    facts = write(out, take, None, title)
    if stills:
        pics = [sheets.label(sheets.scaled(cameos._img(f), 2), label, 14) for label, f in stills]
        rows = [sheets.beside(*pics[i:i + 3]) if len(pics[i:i + 3]) > 1 else pics[i] for i in range(0, len(pics), 3)]
        sheets.label(sheets.stack(*rows, pad=6), title, 16).save(out / "proof.png")
    by = {e["ev"]: e for e in events}
    summary = {
        "flip": {"jerry": by.get("Jerry's menu", {}).get("rows"),
                 "george_opposite": by.get("George's menu (Opposite)", {}).get("rows"),
                 "george_next_battle": by.get("George's menu (battle B)", {}).get("rows")},
        "damage": {"jerry": by.get("Jerry's attack", {}).get("damage"),
                   "george_opposite": by.get("George's attack (Opposite)", {}).get("damage"),
                   "george_next_battle": by.get("George's attack (battle B)", {}).get("damage")}}
    report = {"ok": ok, "battle": battle, "party": ["jerry (slot 0)", "george (slot 1)"],
              "build": {"image": str(src), "what": what}, "patched": patched, "summary": summary,
              "events": events, **facts, "folder": str(out),
              "recorded": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


REMEDY = 15                  # item id
HEAL, FIRE = 54, 49          # materia ids (Heal mastered has Esuna)
ESUNA = 5                    # spell id
RIBBON = 18                  # accessory id


def opposite_more(out: Path | None = None, image=None, battle: int = BATTLE, log=print) -> dict:
    """T389: what `opposite` leaves unverified. Party Jerry (slot 0, Heal mastered) and George (slot 1, Fire,
    Snap! level 1, gauge full). Battle C: George's Fire with no state (the number to compare); Opposite poked
    on (bit 19: the Snap! that sets it is `opposite`'s proof); George's Fire again (x8?); his 1-1 Snap! from the
    Limit menu reached with the flipped pad (x8?); Jerry's Remedy on him, then Esuna (does either clear it?);
    then L1+R1 held on George's flipped menu (escape?). Battle D: George at level 4 wearing a Ribbon uses Do the
    Opposite (does the Ribbon block it?). Battle C is the control (no state); battle D has it poked on. Writes mod.mp4, proof.png, report.json to
    out/<branch>/snaps/george-4-1-opposite-more/."""
    from . import battlecode, scenario
    from .emu import savemap as SM
    from .emu.battle import A_HP, CURSOR_STRIDE, CURSORS, MENU, MENU_IDS, Battle, actor_addr
    from .emu.boot import Machine
    from .preview import ingame, sheets
    GEORGE, JERRY = CHAR["barret"], CHAR["cloud"]
    party = [JERRY, GEORGE]
    g, j = party.index(GEORGE), party.index(JERRY)
    out = out or folder("george-4-1-opposite-more")
    out.mkdir(parents=True, exist_ok=True)
    src, what = ingame.find_build(image)
    after = ingame.clone(ingame.local_copy(src), ingame.try_dir() / "snap-opposite-more.bin")
    patched = patch_image(after, "barret", "1-1", log=log)
    m = Machine(after.with_suffix(".cue"))
    events: list[dict] = []
    frames: list[np.ndarray] = []
    stills: list[tuple[str, np.ndarray]] = []

    def opp() -> bool:
        return bool(m.u32(actor_addr(g)) & battlecode.OPPOSITE)

    def hp(k):
        return m.u32(actor_addr(k) + A_HP)

    def note(**kw):
        kw["second"] = round(len(frames) / FPS, 2)
        events.append(kw)
        log(f"  {kw}")

    def still(label):
        stills.append((label, cameos.same_size(m.frame, cameos.SIZE)))

    def cap(mm):
        if mm.frames % EVERY == 0 and mm.frame is not None:
            frames.append(cameos.same_size(mm.frame, cameos.SIZE))

    def fight():
        b = Battle(m).start(battle)
        b.freeze_enemies()
        for k in sorted(b.enemies()):
            m.poke(actor_addr(k) + A_HP, struct.pack("<II", TOUGH, TOUGH))
        m.run(150)
        return b

    def damage(b, label, fn):
        e = sorted(b.enemies())[0]
        h0 = hp(e)
        try:
            fn(e)
        except Exception as ex:                       # noqa: BLE001 (reported, not hidden)
            note(ev=label, error=str(ex)[:300], opposite=opp())
            return None
        m.run(30)
        still(f"{label}: {h0 - hp(e)} damage")
        note(ev=label, damage=h0 - hp(e), opposite=opp())
        return h0 - hp(e)

    def setup(level: int, slot_bit: int, accessory: int | None = None):
        learned = int.from_bytes(m.read(SM.record(GEORGE) + SM.REC["learned"][0], 2), "little") | slot_bit
        vals = {"limit_level": level, "limit_gauge": 255, "learned": learned, "hp": 999, "base_hp": 999,
                "max_hp": 999, "mp": 999, "base_mp": 999, "max_mp": 999}
        if accessory is not None:
            vals["accessory"] = accessory
        SM.apply(m, SM.Setup(party=party, items=[(0, 9), (7, 9), (REMEDY, 9)], chars={
            GEORGE: SM.CharSetup(GEORGE, vals, weapon_materia=[FIRE | SM.MASTER_AP << 8]),
            JERRY: SM.CharSetup(JERRY, {"hp": 999, "base_hp": 999, "max_hp": 999, "mp": 999, "base_mp": 999,
                                        "max_mp": 999, "limit_gauge": 0},
                                weapon_materia=[HEAL | SM.MASTER_AP << 8])}))

    try:
        scenario.reach_start(m, after.with_suffix(".cue"), {"from": "opening", "warp": "MD1_1"}, log=log)
        m.run(30)
        setup(1, 1)
        m.hooks.append(cap)
        m.record()
        b = fight()
        spells = SM.read_cache(m, g)["magic"]
        fire = min(spells) if spells else None
        note(ev="battle C", george_magic=sorted(spells), jerry_magic=sorted(SM.read_cache(m, j)["magic"]),
             george_limits=[hex(x) for x in SM.read_cache(m, g)["limit_ids"]], opposite=opp())
        damage(b, "George's Fire, no state", lambda e: b.magic(fire, e, g))
        damage(b, "George's Snap! 1-1, no state", lambda e: b.limit(0, e, g))
        note(ev="battle C over", result=b.finish())
        m.run(60)
        setup(1, 1)
        b = fight()
        b.inflict(g, "dual")
        m.run(60)
        note(ev="battle D: Opposite poked on", opposite=opp(), status=hex(m.u32(actor_addr(g))))

        def flipped(row, menu, index, e):
            """George's menu with the pad flipped: Up moves the cursor down a row (the harness's _goto assumes
            the normal pad and oscillates); then the sub-menu's first entries and the target."""
            b.wait_turn(g)
            for _ in range(row):
                m.tap("up", 4, 30)
            note(ev=f"George pressed Up x{row}", row=m.u8(CURSORS["command"] + CURSOR_STRIDE * g + 9))
            m.tap("circle", 4, 2)
            m.run_until(lambda: m.u16(MENU) == MENU_IDS[menu], 120, what=f"{menu} menu")
            m.run(12)
            b._goto(menu, index) if index else None
            m.tap("circle", 4, 2)
            b._target(e)
            b.wait_action(g)
        damage(b, "George's Fire, Opposite (flipped menu)", lambda e: flipped(1, "magic", 0, e))
        damage(b, "George's Snap! 1-1 from the flipped Limit menu, Opposite", lambda e: b.limit(0, e, g))
        b.item(REMEDY, target=g, who=j)
        m.run(30)
        still(f"after Remedy on George: Opposite {opp()}")
        note(ev="Jerry's Remedy on George", opposite=opp(), status=hex(m.u32(actor_addr(g))))
        try:
            b.magic(ESUNA, g, j)
            m.run(30)
            still(f"after Esuna on George: Opposite {opp()}")
            note(ev="Jerry's Esuna on George", opposite=opp(), status=hex(m.u32(actor_addr(g))))
        except Exception as ex:                       # noqa: BLE001
            note(ev="Jerry's Esuna on George", error=str(ex)[:300], opposite=opp())

        def escape(label):
            b.wait_turn(g)
            note(ev=f"{label}: George's menu open, L1+R1 held", opposite=opp())
            t0 = m.frames
            b.release()
            while b.in_battle() and m.frames - t0 < 900:
                m.run(10, "l1+r1")
            note(ev=f"{label}: L1+R1 released", in_battle=b.in_battle(), frames=m.frames - t0)
            return not b.in_battle()
        if not escape("Opposite"):
            b.freeze_enemies()
            b.clear(g, "dual")
            note(ev="control: Opposite cleared by poke", opposite=opp())
            escape("control, no state")
        result = b.finish(kill=b.in_battle())
        note(ev="battle D over", result=result)
        m.run(60)
        setup(4, 1 << 9, accessory=RIBBON)
        b = fight()
        note(ev="battle D: George wears the Ribbon", accessory=SM.read_char(m, GEORGE).get("accessory"), opposite=opp())
        b.limit(0, None, g)
        m.run(60)
        still(f"Do the Opposite with a Ribbon: Opposite {opp()}")
        note(ev="Do the Opposite with a Ribbon", opposite=opp(), status=hex(m.u32(actor_addr(g))))
        b.finish()
        ok = True
    except Exception as e:
        note(ev="FAILED", error=str(e)[:400], menu=m.u16(MENU))
        ok = False
    finally:
        pcm = m.recorded() if m.recording is not None else np.zeros((0, 2), np.int16)
        rate = m.sample_rate
        m.close()
        for p in (after, after.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    title = "Do the Opposite (george-4-1): magic, a Snap!, cures, escape, Ribbon"
    facts = write(out, Take(frames, pcm, rate, (0, 0)), None, title)
    if stills:
        pics = [sheets.label(sheets.scaled(cameos._img(f), 2), label, 14) for label, f in stills]
        rows = [sheets.beside(*pics[i:i + 3]) if len(pics[i:i + 3]) > 1 else pics[i] for i in range(0, len(pics), 3)]
        sheets.label(sheets.stack(*rows, pad=6), title, 16).save(out / "proof.png")
    report = {"ok": ok, "battle": battle, "party": ["jerry (slot 0)", "george (slot 1)"],
              "build": {"image": str(src), "what": what}, "patched": patched, "events": events, **facts,
              "folder": str(out), "recorded": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


if __name__ == "__main__":       # python -m fs7.snaprec double-dip [OUT|-] [ONLY...] | opposite [OUT] | opposite-more [OUT]
    import sys
    if sys.argv[1:2] == ["double-dip"]:
        double_dip(Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None, only=tuple(sys.argv[3:]))
    elif sys.argv[1:2] == ["opposite"]:
        rep = opposite(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
        print(json.dumps(rep["summary"], indent=1), rep["folder"], "ok" if rep["ok"] else "FAILED")
    elif sys.argv[1:2] == ["support"]:
        # T408: a support Snap! with the party prepared: python -m fs7.snaprec support WHO SLOT [BATTLE] [PARTY_SLOT]
        # [hp=300] [poison,silence] -- its report's party_state shows the heal / cure / barrier / gauge on both discs
        who, slot, *rest = sys.argv[2:]
        nums = [int(x) for x in rest if x.isdigit()]
        prep = {}
        for x in rest:
            if x.startswith("hp="):
                prep["hp"] = int(x[3:])
            elif not x.isdigit():
                prep["status"] = x.split(",")
        rep = record(who, slot, battle=nums[0] if nums else None, party_slot=nums[1] if len(nums) > 1 else 0,
                     prep=prep or {"hp": 300})
        print(json.dumps({k: rep[k].get("party_state") for k in ("mod", "ff7") if k in rep}, indent=1), rep["folder"])
    elif sys.argv[1:2] == ["poses"]:
        # T414: python -m fs7.snaprec poses WHO SLOT [BATTLE] [OUT|-] [take ...]
        who, slot, *rest = sys.argv[2:]
        bat = int(rest.pop(0)) if rest and rest[0].isdigit() else BATTLE
        dest = rest.pop(0) if rest else "-"
        rep = poses(who, slot, None if dest == "-" else Path(dest), battle=bat, only=tuple(rest))
        print(json.dumps({k: {"ok": v["ok"], "posed": v["posed"], "result": v["result"],
                              "changed_after": v["changed_after"]} for k, v in rep["takes"].items()}, indent=1),
              "ok" if rep["ok"] else "FAILED")
    elif sys.argv[1:2] == ["opposite-more"]:
        rep = opposite_more(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
        print(rep["folder"], "ok" if rep["ok"] else "FAILED")
