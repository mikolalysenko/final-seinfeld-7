"""Get Out: the shove launches the foe across the arena into Final Heaven's own explosion.

The native master keeps its target selection and hit callback; its late
presentation beats move forty steps earlier. The 31-step victim callback keeps
its damage and actor-state restoration, but now also travels away from Elaine
(T370): a flat, fast flight for FLY steps, then it stops dead ("the wall") and
drops. Final Heaven's own blast (spawn 0x801BB364, its three satellites and the
debris) is re-enabled and fired at the foe's live position on that impact step
instead of the shove's contact point. The landing still restores the foe's home
position, under the blast.

Code space: the gathering-particle block 0xBB58..0xBE14 is dead (its entry is
branched over since T355), so the two small stubs live there.
"""
from __future__ import annotations
import struct

BASE = 0x801B0000
CONTACT = 0x59 - 40     # master step of the shove's contact (and the victim callback's spawn)
FLY = 9                 # victim steps of horizontal flight before it hits "the wall"
SPEED = 190             # world units a step, away from Elaine
BACK = 11               # victim steps of the rebound off the wall back to its start (T393)
BACK_SPEED = -(-FLY * SPEED // BACK)   # world units a step on the way back (rounded up: home by FLY + BACK)
GRAVITY = 14            # launch 140 up, gravity 14 (+1/16 a step): lands on victim step 21 = FLY + BACK + 1
IMPACT = CONTACT + FLY + 1
BLAST = 650             # the blast's size (FF7: 1000-1900, from the foe's height)
STUB = 0xBB60           # inside the dead particle block


class Asm:
    """A tiny MIPS I assembler: explicit delay slots, labels resolved on `code()`."""

    def __init__(self, at: int):
        self.at, self.w, self.labels, self.fix = at, [], {}, []

    def emit(self, x):
        self.w.append(x & 0xFFFFFFFF)

    def i(self, op, rs, rt, imm):
        self.emit((op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF))

    def r(self, fn, rs=0, rt=0, rd=0, sh=0):
        self.emit((rs << 21) | (rt << 16) | (rd << 11) | (sh << 6) | fn)

    def label(self, name):
        self.labels[name] = len(self.w)

    def br(self, op, rs, rt, name):
        self.fix.append((len(self.w), name))
        self.i(op, rs, rt, 0)
        self.emit(0)                            # delay slot

    def bne(self, rs, rt, name): self.br(5, rs, rt, name)
    def beq(self, rs, rt, name): self.br(4, rs, rt, name)
    def bgez(self, rs, name): self.br(1, rs, 1, name)
    def lui(self, rt, v): self.i(15, 0, rt, v)
    def ori(self, rt, rs, v): self.i(13, rs, rt, v)
    def addiu(self, rt, rs, v): self.i(9, rs, rt, v)
    def slti(self, rt, rs, v): self.i(10, rs, rt, v)
    def lh(self, rt, o, b): self.i(33, b, rt, o); self.emit(0)
    def lbu(self, rt, o, b): self.i(36, b, rt, o); self.emit(0)
    def lw(self, rt, o, b): self.i(35, b, rt, o); self.emit(0)
    def sh(self, rt, o, b): self.i(41, b, rt, o)
    def addu(self, rd, rs, rt): self.r(33, rs, rt, rd)
    def subu(self, rd, rs, rt): self.r(35, rs, rt, rd)
    def mul(self, rd, rs, rt): self.r(24, rs, rt); self.r(18, rd=rd); self.emit(0); self.emit(0)

    def jal(self, a, slot=0):
        self.emit((3 << 26) | ((a >> 2) & 0x3FFFFFF)); self.emit(slot)

    def j(self, a, slot=0):
        self.emit((2 << 26) | ((a >> 2) & 0x3FFFFFF)); self.emit(slot)

    def code(self) -> bytes:
        for at, name in self.fix:
            self.w[at] |= (self.labels[name] - at - 1) & 0xFFFF
        return struct.pack(f"<{len(self.w)}I", *self.w)

    def end(self) -> int:
        return self.at + 4 * len(self.w)


ZERO, AT, V0, V1, A0, A1, A2 = 0, 1, 2, 3, 4, 5, 6
T0, T1, T2, T3, T4, S2, S6, SP = 8, 9, 10, 11, 12, 18, 22, 29


def master_stub(a: Asm):
    """Replaces the master's step-89 block head (0xC330): contact sound; impact: blast at the foe."""
    a.lh(V1, 2, S6)
    a.ori(V0, ZERO, CONTACT)
    a.bne(V1, V0, "impact")
    a.addiu(A0, S6, 4)
    a.jal(0x800D56A8)
    a.ori(A0, ZERO, 0x20)
    a.addu(A1, V0, ZERO)
    a.jal(0x800D55F4, slot=(13 << 26) | (A2 << 16) | 733)     # ori a2, zero, 733: rubbery contact
    a.lh(V1, 2, S6)
    a.label("impact")
    a.ori(V0, ZERO, IMPACT)
    a.bne(V1, V0, "out")
    a.lh(A0, 0x14, S6)                          # the foe's focus bone, where it is now
    a.ori(T0, ZERO, 0xB9C)
    a.mul(T0, A0, T0)
    a.lui(AT, 0x8015)
    a.addu(AT, AT, T0)
    a.lbu(A1, 0x190F, AT)
    a.jal(0x800D3994, slot=(9 << 26) | (S6 << 21) | (A2 << 16) | 4)   # addiu a2, s6, 4
    a.j(BASE + 0xC340)                          # FF7's blast spawn, its satellites and its boom
    a.label("out")
    a.j(BASE + 0xC5B4)


def victim_stub(a: Asm):
    """Hooked at 0xA79C (the airborne position store): push the foe's z away from Elaine for FLY steps, then
    (T393) bring it back off the wall to its start over BACK steps, so it lands where the battle puts it: the hit
    on landing returns a foe to its home spot, which used to snap it there from the wall."""
    a.addu(V0, V0, V1)                          # FF7's instruction at 0xA7A0 (0xA79C's runs in the jump's slot)
    a.lh(T0, 2, S2)                             # the victim's step
    a.slti(T1, T0, FLY + 1)
    a.beq(T1, ZERO, "rebound")
    a.ori(T1, ZERO, SPEED)                      # out: step * SPEED
    a.mul(T0, T0, T1)
    a.beq(ZERO, ZERO, "done")
    a.label("rebound")                          # back: FLY * SPEED - (step - FLY) * BACK_SPEED, not below 0
    a.addiu(T0, T0, -FLY)
    a.ori(T1, ZERO, BACK_SPEED)
    a.mul(T0, T0, T1)
    a.ori(T1, ZERO, FLY * SPEED)
    a.subu(T0, T1, T0)
    a.bgez(T0, "done")
    a.addu(T0, ZERO, ZERO)
    a.label("done")
    a.lui(T2, 0x801F)
    a.lw(T2, 0x3D5C, T2)                        # the caster
    a.ori(T3, ZERO, 0xB9C)
    a.mul(T2, T2, T3)
    a.lui(AT, 0x8015)
    a.addu(T2, T2, AT)
    a.lh(T2, 0x1A50, T2)                        # her z
    a.lui(T4, 0x801F)
    a.lh(T4, 0x5338, T4)                        # the foe's start z
    a.subu(T4, T4, T2)
    a.bgez(T4, "away")
    a.subu(T0, ZERO, T0)
    a.label("away")
    a.lh(T1, 0x24, SP)
    a.addu(T1, T1, T0)
    a.sh(T1, 0x24, SP)
    a.j(BASE + 0xA7A4)


def _i(op, rs, rt, imm):
    return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


def changes(blob):
    patches = []

    def patch(at, raw, about):
        patches.append(dict(at=hex(at), old=blob[at:at + len(raw)].hex(), new=raw.hex(), about=about))

    def branch(at, to):
        patch(at, struct.pack('<I', 0x10000000 | ((to - at - 4) // 4 & 65535)), 'Skip competing effects')
    # Suppress the gathering orb callback and particles; its lifetime otherwise
    # outlasts the tightened master. Keep the hit callback and target selection.
    branch(0xbae4, 0xbb18)
    branch(0xbb50, 0xbe14)
    patch(0xbb1c, struct.pack('<H', 74), 'Audience laugh after the landing')
    patch(0xbb3c, struct.pack('<H', 732), 'Short audience laugh')
    for at in [0xbe18, 0xc24c, 0xc254, 0xc27c, 0xc2b4, 0xc2bc, 0xc928, 0xc968, 0xca84]:
        old = struct.unpack_from('<H', blob, at)[0]
        patch(at, struct.pack('<H', old - 40), 'Tighten the charge by forty steps')
    for at in [0xbfd4, 0xc98c, 0xc9b4, 0xc9e8]:
        old = struct.unpack_from('<h', blob, at)[0]
        patch(at, struct.pack('<h', old + 40), 'Tighten the charge by forty steps')
    # The blast's debris starts on the impact step; the stage fade and the end wait for the blast.
    branch(0xc5c4, 0xc924)        # no debris: its green shards and black holes are not the joke
    for at in [0xcc20, 0xcc6c]:
        old = struct.unpack_from('<H', blob, at)[0]
        patch(at, struct.pack('<H', old - 40 + FLY + 8), 'End after the blast')
    old = struct.unpack_from('<h', blob, 0xcc4c)[0]
    patch(0xcc4c, struct.pack('<h', old + 40 - FLY - 8), 'End after the blast')
    # A fixed, smaller blast (FF7 scales it from the foe's height, 1000-1900): a full-size pillar engulfs the
    # camera and its wall draws one white frame as it passes the lens.
    patch(0xbebc, struct.pack('<I', 0x34140000 | BLAST), 'Smaller blast: fixed size')
    patch(0xbec0, struct.pack('<I', 0x2a820000), 'Smaller blast: no minimum')
    branch(0xc3ec, 0xc59c)        # no satellite swirls: one clean pillar of fire at the wall
    # Leave actors visible and keep the arena lighting normal.
    for at in [0xbe38, 0xc2a0, 0xcc94]:
        patch(at, bytes(4), 'Keep the physical shove visible')
    # Keep a single readable shot and remove hit/landing white-outs.
    for at in [0xc9dc, 0xa96c, 0xc97c, 0xc9a4]:
        patch(at, bytes(4), 'No white-out or afterimage')
    branch(0xbfdc, 0xc248)
    branch(0xc2b8, 0xc330)
    # The two stubs, in the dead particle block, and their hooks.
    a = Asm(BASE + STUB)
    master_stub(a)
    entry_victim = a.end()
    victim_stub(a)
    raw = a.code()
    assert STUB + len(raw) <= 0xBE0C, hex(STUB + len(raw))
    patch(STUB, raw, 'Get Out stubs in the dead particle block')
    patch(0xc330, struct.pack('<II', (2 << 26) | ((BASE + STUB) >> 2 & 0x3FFFFFF), 0),
          'Contact sound; Final Heaven blast at the foe on the wall impact')
    patch(0xa79c, struct.pack('<II', (2 << 26) | (entry_victim >> 2 & 0x3FFFFFF),
                              struct.unpack_from('<I', blob, 0xa79c)[0]),
          'The foe flies away from Elaine')
    camera = []
    for name, offset, x, nx in [('STAGE1/CAMDAT0.LZS', 0, '18fc', '3cf6'), ('STAGE1/CAMDAT1.LZS', 0, 'e803', 'c409'),
                                ('STAGE1/CAMDAT2.LZS', 1, '18fc', '3cf6')]:
        camera += [dict(file=name, id=69, script=0, offset=2 + offset, old=x, new=nx),
                   dict(file=name, id=69, script=0, offset=4 + offset, old='30f8', new='18fc'),
                   dict(file=name, id=69, script=0, offset=8 + offset, old='e4', new='ff')]

    # T393: the landing (back at its start, which is its home spot) puts back the foe's own rotation, saved at the
    # launch (0x801F533C, what the callback's end restores), instead of FF7's head-down pitch and spun yaw: it lands
    # on its feet where it stood, so neither the callback's end nor the battle's reset at the action's end moves it.
    words = [_i(15, 0, AT, 0x801F), _i(35, AT, V1, 0x533C), _i(35, AT, A0, 0x5340), _i(15, 0, AT, 0x8015),
             (AT << 21) | (V0 << 16) | (AT << 11) | 0x21, _i(43, AT, V1, 0x1A44), _i(43, AT, A0, 0x1A48),
             0x10000000 | ((0xA924 - 0xA8B8) // 4 & 0xFFFF), 0]
    assert blob[0xa898:0xa89c] == struct.pack('<I', 0x34030800)
    patch(0xa898, struct.pack(f'<{len(words)}I', *words), 'Land on its feet at home')
    patch(0xa51c, struct.pack('<I', 0x3402008c), 'Flat launch: speed 140')
    patch(0xa55c, struct.pack('<I', 0x34020000 | GRAVITY), f'Flat launch: gravity {GRAVITY} (lands back at its start)')
    return patches, camera
