"""FF7 (NTSC-U, SCUS-94163) RAM addresses, found and checked with the
headless driver (fs7.emu.boot). docs/FORMATS.md "RAM map" says how each was
found. Addresses are KSEG0: 0x80000000 + offset into the 2 MiB of main RAM.
"""

from __future__ import annotations

import struct

BASE = 0x80000000

# -- savemap: the save block the game keeps in RAM and copies to the memory
# card. Offsets inside it follow the community savemap layout (the PC save
# slot): character records of 0x84 bytes from +0x54, name at +0x10 in each.
SAVEMAP = 0x8009C6E4
CHAR_RECORDS = SAVEMAP + 0x54   # 9 x 0x84 bytes; Cloud, Barret, Tifa, Aeris, Red XIII, ...
CHAR_SIZE = 0x84
GIL = SAVEMAP + 0x0B7C          # u32
PLAYTIME = SAVEMAP + 0x0B80     # u32 seconds
GAME_MOMENT = SAVEMAP + 0x0BA4  # u16, bank 1 var 0: story progress
SONG = 0x8009A14E               # u16: the AKAO song id the sound driver is playing (0 once a one-shot ends)
MUSIC_VOLUME = 0x80062F5E       # u8: the sound driver's music volume (127 in fields and battles); held at 0, the
                                # music and its reverb fall silent and the sound effects play on (T622)
PARTY_CHANGED = 0x80071E34      # u8: set to 1 by the field's party opcodes (PRTYP/PRTYM/PRTYE, through 0x800CF5A0);
                                # the next field menu or battle start reloads MENU/LIMTMENU.MNU, copies each
                                # party member's limit records into the party cache and clears it (T092)
FIELD_DAT = 0x80114FE4          # every field DAT loads here (up to 77,776 bytes)

# -- field engine
FIELD_ID = 0x8009A05C           # u16 field (map) id; 0 until New Game; follows MAPJUMP at once
MODULE = 0x8009A1C8             # u8 main-loop module: 0 boot/title, 7 field (and its menu, and the world map), 2 battle
FIELD_SCRIPT = 0x80115000       # section 0 (script + strings) of the loaded field .DAT
FIELD_MAGIC = 0x0502            # u16 at FIELD_SCRIPT while a map is loaded; a battle overwrites it (0)
PLAYER_POS = 0x80074EB0         # 3 x s32, 20.12 fixed x, y, z of field model 0 (fs7.emu.walk.MODELS + 0x0C),
                                # Cloud's on every map checked; fs7.emu.walk.leader() finds the leader's model

# The field engine's pending request. MAPJUMP fills the record and sets the
# request byte; the main loop acts on it at the end of the frame.
REQUEST = 0x8009ABF5            # u8: 0 none, 1 map jump, 2 battle, 3/4 movie, 6 naming screen, 9 menu
REQUEST_ARG = 0x8009ABF6        # u16: field id (jump), battle scene, movie id
JUMP_X = 0x8009ABF8             # s16
JUMP_Y = 0x8009ABFA             # s16
JUMP_TRIANGLE = 0x8009AC16      # u16 walkmesh triangle
JUMP_DIRECTION = 0x8009AC18     # u8 facing (0-255)

REQUESTS = {0: "none", 1: "map jump", 2: "battle", 3: "movie", 4: "movie", 6: "naming", 9: "menu"}

# The field's main loop (0x800A25B8) stores the frame parity here on every pass (one pass per
# 2 frames), so it toggles only while the loop runs. A jump clears REQUEST before the new map's
# files are read (MIM, DAT, BSX, each party member's BCX, FIELD.TDB): the field reads idle but
# shows black and ignores the pad (△ included) until the loop starts, 78-126 frames later on
# FF7's own layout, ~50 more once those files moved to the end of the disc (T185).
FIELD_TICK = 0x8009ABF4         # u8

# Field leader (T087, fs7.emu.leader; docs/FORMATS.md "Field leader"). The PC
# opcode (0xA0 <character>, handler 0x800CEB94) records entity -> character
# in CHAR_ENTITY, then compares the character with FIELD_PARTY[0..2]: slot 0
# makes that entity the player (its model index goes to *PLAYER_INFO + 0x2A),
# slots 1-2 hide it. FIELD_PARTY is not the savemap party at +0x4F8 (which the
# battle reads); poke it before a map loads (a jump to the same map works).
FIELD_PARTY = 0x8009D391        # 3 x u8 character ids, 0xFF empty (savemap + 0xCAD)
CHAR_ENTITY = 0x8009AD30        # u8[char]: the entity that ran PC <char> on this map (0xFF none)
ENTITY_MODEL = 0x8007EB98       # u8[entity]: its field model index (0xFF none)
PLAYER_INFO = 0x8009C6E0        # pointer; +0x2A s16 = the player's model index
MODELS = 0x8009C544             # pointer to the field models, MODEL_SIZE bytes each
MODEL_SIZE = 0x84               # +0x0C/+0x10/+0x14 x, y, z (s32, 20.12), +0x38 u8 direction,
                                # +0x72 u16 walkmesh triangle
FIELD_OPCODES = 0x800E0228      # the field script interpreter's 256 handlers (PC = [0xA0])

# Field movies (T050, docs/FORMATS.md "Field movies")
MOVIE_FRAME = 0x8009AC7C        # u16: the frame counter MVIEF reads (STR frame number being decoded,
                                # 2-3 ahead of the picture, in step with the movie's sound)
FIELD_CAMERA = 0x80077F3C       # 38 bytes: the field camera; a movie frame's camera block while one plays
MODULES = {0: "title", 2: "battle", 7: "field"}

# Battle models (T100, docs/FORMATS.md "Battle animation roles"): one 0xB9C-byte record per
# battle actor k (0-2 party, 4-9 enemies, as in the actor table at 0x800F83E0). The engine
# rewrites both bytes every frame (poking them changes nothing).
BATTLE_MODEL_STRIDE = 0xB9C
ANIM_SCRIPT = 0x801518E6        # u8 + STRIDE*k: animation script running (index into the model's section 1 table)
ANIM_SLOT = 0x801518F2          # u8 + STRIDE*k: animation slot playing (body slot of the model file)

# Default watches for the play server (label, address, size in bytes)
WATCHES = [
    ("field", FIELD_ID, 2),
    ("module", MODULE, 1),
    ("request", REQUEST, 1),
    ("moment", GAME_MOMENT, 2),
    ("gil", GIL, 4),
]


def jump_request(field_id: int, x: int, y: int, triangle: int, direction: int = 0) -> list[tuple[int, bytes]]:
    """Pokes that make the field engine jump, in order (the request byte
    last). Only safe while a field is running with no request pending:
    `MODULE == 7 and REQUEST == 0`. Poking only the request byte with a
    stale record jumps to field 0, a black screen."""
    return [(REQUEST_ARG, struct.pack("<Hhh", field_id, x, y)),
            (JUMP_TRIANGLE, struct.pack("<H", triangle)),
            (JUMP_DIRECTION, bytes([direction & 0xFF])),
            (REQUEST, b"\x01")]


def battle_request(battle_id: int) -> list[tuple[int, bytes]]:
    """Pokes that start battle `battle_id` (scene * 4 + formation; 300 = the
    first fight, two MPs) like a field script's BATTLE. Same rule as a jump:
    only on an idle field (`MODULE == 7 and REQUEST == 0`)."""
    return [(REQUEST_ARG, struct.pack("<H", battle_id)), (REQUEST, b"\x02")]


def field_loaded(m) -> bool:
    """A field map is in RAM (not a battle: a battle started on demand leaves
    the module byte at 7 and, once fs7.emu.battle clears it, the request at 0)."""
    return m.u16(FIELD_SCRIPT) == FIELD_MAGIC


def char_name_addr(slot: int) -> int:
    return CHAR_RECORDS + CHAR_SIZE * slot + 0x10


def snapshot(m) -> dict:
    return {"frame": m.frames, "module": MODULES.get(m.u8(MODULE), m.u8(MODULE)),
            "field": m.u16(FIELD_ID), "request": REQUESTS.get(m.u8(REQUEST), m.u8(REQUEST)),
            "moment": m.u16(GAME_MOMENT), "gil": m.u32(GIL)}
