"""T377: Peterman's Catalogue outcomes, dressed in their own effect files.

Cait Sith's Slots plays its reel result from effect files no limit record
names (docs/LIMITS.md "Peterman's Catalogue outcomes"). `snap_comedy.peterman`
puts `outcomes()` into catalogue.json; fs7.snaps applies each file's meshes
in place (the effect's code keeps moving, timing and hitting with them).
Mesh frames: FF7 units, the effect mesh's own axes (for TSOL: -z up).
"""
from __future__ import annotations

import numpy as np
import snap_kit as K
import cameo_kit as C

KHAKI = (160, 132, 78)
KHAKI_DARK = (118, 96, 56)
HELMET = (226, 218, 190)
SKIN = (232, 176, 136)
BROWN = (96, 58, 30)
BRASS = (200, 160, 48)


def old_mesh(effect, at):
    return next(m for o, _, m in K.effect_meshes(effect) if o == at)


def fit(effect, at, soup, note):
    data = K.mesh_json(soup, old_mesh(effect, at), note=note)
    capacity = next(n for o, n, _ in K.effect_meshes(effect) if o == at)
    if data['bytes'] > capacity:
        raise ValueError(f'{effect} {at:#x}: {data["bytes"]} > {capacity} bytes')
    return data


# -- Safari (Toy Soldier, TSOL) ----------------------------------------------------------------------------
# Six wind-up toy soldiers march out and fire. Each is a body (head, hat and
# coat: 1380 bytes), an arm, a rifle and two boots. The body becomes a tiny
# explorer under an enormous pith helmet with a brass wind-up key in his
# back; the rifle a popgun with a cork; the boots khaki socks and brown boots.
TSOL_BODIES = (0x8F8, 0x1044, 0x1790, 0x232C, 0x2A78, 0x31C4)
TSOL_ARMS = (0xE5C, 0x15A8, 0x1CF4, 0x2890, 0x2FDC, 0x3728)
TSOL_GUNS = (0xF90, 0x16DC, 0x1E28, 0x29C4, 0x3110, 0x385C)
TSOL_BOOTS = (0x1EDC, 0x1FF0, 0x2104, 0x2218, 0x3910, 0x3A24, 0x3B38, 0x3C4C, 0x3D60, 0x3E74, 0x3F88, 0x409C)


def explorer():
    # The helmet: a broad flat brim and a tall dome. -z is up.
    helmet = C.tube([(0, 0, -205), (0, 0, -216), (0, 0, -292)],
                    [124, 58, 22], [HELMET, (214, 200, 162), (255, 250, 230)], sides=6, twist=np.pi / 6)
    # Head, coat and shorts as one square column: a flat step makes the shoulders.
    body = C.tube([(0, 0, -205), (0, 0, -150), (0, 0, -149), (0, 0, -48), (0, 0, 30)],
                  [34, 34, 62, 60, 56], [SKIN, SKIN, KHAKI, KHAKI, KHAKI_DARK], sides=4, twist=np.pi / 4)
    # The wind-up key, sticking out of his back (+y).
    key = C.box((-50, 44, -130), (50, 58, -76), BRASS)
    return C.Soup.join([helmet, body, key]).scaled(1.3)


def by_height(like, colours):
    """Recolour FF7's part by each polygon's height (z, -z up): [(below this z, colour)], last catch-all."""
    V = np.array(like.vertices, float)

    def colour_of(p, k):
        z = float(np.mean([V[i][2] for i in p.v]))
        for limit, c in colours:
            if z < limit:
                return c
        return colours[-1][1]
    return colour_of


def safari():
    meshes = {}
    body = explorer()
    for at in TSOL_BODIES:
        meshes[f'{at:#x}'] = fit('TSOL', at, body, 'Wind-up explorer: huge pith helmet, moustache, khaki, brass key')
    for at in TSOL_ARMS:
        like = old_mesh('TSOL', at)
        meshes[f'{at:#x}'] = K.recoloured(like, by_height(like, [(-80, SKIN), (99999, KHAKI)]))
    # The rifle shortened to a popgun with a white cork in the muzzle.
    for at in TSOL_GUNS:
        like = old_mesh('TSOL', at)
        like.vertices = [(x * 3, y * 3, int(z * .55)) for x, y, z in like.vertices]
        meshes[f'{at:#x}'] = K.recoloured(like, by_height(like, [(-150, (250, 244, 222)), (99999, BROWN)]))
    for at in TSOL_BOOTS:
        like = old_mesh('TSOL', at)
        meshes[f'{at:#x}'] = K.recoloured(like, by_height(like, [(-30, SKIN), (0, KHAKI), (99999, BROWN)]))
    return {'meshes': meshes}


# -- Free Gift (Toy Box, TOYBOX) ----------------------------------------------------------------------------
# Toy Box drops one of four objects on the foe (FF7: a hammer, a "?" weight, a
# giant chocobo, a moogle hut; picked at random). Each becomes a catalogue
# item the size of a house: a canoe with its paddle, a steamer trunk, a
# car-sized walking shoe and the catalogue itself, standing open like a tent.
# Frames: y down (the objects' bottoms at y = 0 or 100), FF7's sizes kept.
TOYBOX_HAMMER, TOYBOX_WEIGHT, TOYBOX_CHOCOBO, TOYBOX_HUT = 0xAA54, 0xBDB8, 0xCA6C, 0x100E0
WOOD = (150, 98, 52)
CANOE_RED = (178, 52, 36)
LEATHER = (112, 70, 36)
BRASS2 = (210, 170, 60)
CREAM = (236, 226, 196)


def canoe():
    # The hammer lands with its head upright (along x) and its handle sideways (+y), so a hull built along x
    # stood on end like a red surfboard. The canoe lies along the handle instead: long and pointed across the
    # screen, its depth along x, a paddle standing in it.
    ys = [-1250, -1050, -800, -560, -320, -100, 100]
    half = [0, 160, 240, 260, 240, 160, 0]
    rim = [-170, -60, -20, 0, -20, -60, -170]        # the gunwale line, its ends swept up (x)
    keel = [-170, 130, 200, 220, 200, 130, -170]
    tris, cols = [], []
    for i in range(len(ys) - 1):
        a0, a1 = (rim[i], ys[i], -half[i]), (rim[i + 1], ys[i + 1], -half[i + 1])
        b0, b1 = (rim[i], ys[i], half[i]), (rim[i + 1], ys[i + 1], half[i + 1])
        k0, k1 = (keel[i], ys[i], 0), (keel[i + 1], ys[i + 1], 0)
        tris += C.quad(a0, a1, k1, k0) + C.quad(b0, k0, k1, b1)
        cols += [CANOE_RED] * 4
        tris += C.quad(a0, b0, b1, a1)                    # the open top, dark inside
        cols += [(70, 30, 20)] * 2
    hull = C.facets(tris, cols, (60, -575, 0), lit=(.5, .3))
    rails = [C.box((-40, -1000, s * 245 - 20), (10, -150, s * 245 + 20), (214, 170, 110)) for s in (-1, 1)]
    thwarts = [C.box((-30, y - 25, -250), (0, y + 25, 250), WOOD) for y in (-800, -350)]
    # Seen in the engine, +x is up there and the camera crops the top: turn the boat keel-down and lower it
    # (x -> -x - 350), with the paddle standing up out of it.
    boat = C.Soup.join([hull, *rails, *thwarts])
    boat.pos[..., 0] = -boat.pos[..., 0] - 350
    boat.pos = boat.pos[:, [0, 2, 1]]                 # the mirror flips the winding: swap two corners back
    boat.col = boat.col[:, [0, 2, 1]]
    shaft = C.box((-360, -700, -15), (300, -670, 15), WOOD)
    blade = C.box((300, -740, -10), (520, -630, 10), WOOD)
    return C.Soup.join([boat, shaft, blade])


def trunk():
    body = C.box((-880, -1300, -620), (880, 0, 620), (110, 62, 34))
    lid = C.box((-900, -1560, -640), (900, -1300, 640), (128, 74, 40))
    bands = [C.box((x - 50, -1580, -660), (x + 50, 20, 660), (64, 40, 24)) for x in (-500, 500)]
    corners = [C.box((x * 900 - 90 * (x > 0), -1580, z * 640 - 90 * (z > 0)),
                     (x * 900 + 90 * (x < 0), -1400, z * 640 + 90 * (z < 0)), BRASS2) for x in (-1, 1) for z in (-1, 1)]
    lock = C.box((-90, -1360, -680), (90, -1180, -640), BRASS2)
    sticker = C.box((180, -900, -632), (480, -600, -622), (220, 200, 120))
    return C.Soup.join([body, lid, *bands, *corners, lock, sticker])


def shoe():
    # A walking shoe the size of a car: built along z, toe at +z, then turned to lie along x.
    sole = C.box((-650, -260, -1060), (650, -100, 1700), (60, 44, 34))
    heel = C.box((-640, -1100, -1060), (640, -260, -200), LEATHER)
    vamp = C.tube([(0, -600, -200), (0, -560, 600), (0, -420, 1300), (0, -300, 1650)],
                  [(640, 520), (620, 400), (560, 260), (420, 120)], LEATHER, sides=8)
    collar = C.tube([(0, -1100, -620), (0, -1180, -620)], [520, 470], (80, 50, 26), sides=8)
    tongue = C.box((-260, -1400, -380), (260, -700, -200), (140, 92, 52))
    laces = [C.box((-330, -1000 + 120 * i - 10 * i, -160 + 160 * i), (330, -960 + 120 * i - 10 * i, -110 + 160 * i),
                   (232, 220, 190)) for i in range(4)]
    # Turned side-on: the chocobo faces the camera, and a shoe seen toe-first is a brown lump.
    return C.Soup.join([sole, heel, vamp, collar, tongue, *laces]).moved((0, 0, -320)).turned(C.ry(90))


def catalogue_tent():
    # The catalogue, open face-down like a tent: two covers meeting at the spine.
    def board(sign):
        a, b = (0, -1780, -860), (0, -1780, 860)
        c, d = (sign * 800, 0, 860), (sign * 800, 0, -860)
        cover = C.facets(C.quad(a, b, c, d), [CREAM] * 2, (0, -400, 0), lit=(.5, .3))
        inner = C.facets(C.quad(a, d, c, b), [(250, 246, 232)] * 2, (sign * 2000, 2000, 0))
        def on(t, z, lift=12):          # a point on the cover, lifted off it towards the outside
            return (sign * (800 * t + .91 * lift), -1780 * (1 - t) - .41 * lift, z)

        def patch(t0, t1, z0, z1, colour, lift=12):
            return C.facets(C.quad(on(t0, z0, lift), on(t0, z1, lift), on(t1, z1, lift), on(t1, z0, lift)),
                            [colour] * 2, (0, -400, 0))
        band = patch(.12, .26, -861, 861, (170, 40, 40))          # the masthead
        tiger = patch(.42, .82, -380, 380, TIGER)                   # the cover drawing: a tiger, of course
        stripes = [patch(.42, .82, z - 30, z + 30, STRIPE, 20) for z in (-220, 0, 220)]
        return C.Soup.join([cover, inner, band, tiger, *stripes])
    spine = C.box((-60, -1820, -870), (60, -1740, 870), (120, 30, 30))
    # Turned so a cover faces the camera (spine across the screen); edge-on it was a thin white A.
    return C.Soup.join([board(-1), board(1), spine]).turned(C.ry(90))


def free_gift():
    return {'meshes': {f'{TOYBOX_HAMMER:#x}': fit('TOYBOX', TOYBOX_HAMMER, canoe(), 'Canoe and paddle'),
                       f'{TOYBOX_WEIGHT:#x}': fit('TOYBOX', TOYBOX_WEIGHT, trunk(), 'Steamer trunk'),
                       f'{TOYBOX_CHOCOBO:#x}': fit('TOYBOX', TOYBOX_CHOCOBO, shoe(), 'Car-sized walking shoe'),
                       f'{TOYBOX_HUT:#x}': fit('TOYBOX', TOYBOX_HUT, catalogue_tent(), 'The catalogue, open like a tent')}}


# -- Tiger Dance (Mog Dance, MDANCE) ------------------------------------------------------------------------
# FF7's moogle pops up and dances. It becomes a little stuffed tiger like the
# one Peterman rides: orange, black stripes, a white muzzle. The
# moogle's wings and antenna stalks are folded away (empty triangles keep the
# effect's counts happy). -z up, the face at +y.
MD_HEAD, MD_BODY = 0x8A8, 0x151C
MD_EARS = (0x2528, 0x270C)      # thin plates by the head (black blobs when tried as wheels)
MD_FEET = (0x34B4, 0x37BC)
MD_STALKS = (0x28F0, 0x29A4)
MD_WINGS = (0x2A58, 0x2E5C)
MD_ARMS = (0x3260, 0x3AC4)
MD_PAWS = (0x3618, 0x3920)
TIGER = (232, 120, 30)
STRIPE = (30, 22, 18)
WHITE = (240, 232, 214)


def tiger_head():
    head = C.tube([(0, 0, 30), (0, 0, -10), (0, 0, -100), (0, 0, -140)], [60, 84, 80, 40], TIGER, sides=8)
    ears = [C.box((s * 40, -20, -165), (s * 75, 10, -120), TIGER) for s in (-1, 1)]
    muzzle = C.box((-40, 70, -60), (40, 100, -10), WHITE)
    nose = C.box((-14, 100, -60), (14, 108, -44), STRIPE)
    eyes = [C.box((s * 22 - 8, 80, -92), (s * 22 + 8, 88, -78), STRIPE) for s in (-1, 1)]
    stripes = [C.box((-30 + 30 * i - 4, -40, -144), (-30 + 30 * i + 4, 30, -136), STRIPE) for i in range(3)]
    return C.Soup.join([head, *ears, muzzle, nose, *eyes, *stripes])


def tiger_body():
    body = C.tube([(0, 0, 9), (0, 0, -60), (0, 0, -150)], [70, 78, 60], TIGER, sides=8)
    belly = C.box((-40, 62, -120), (40, 84, -10), WHITE)
    stripes = [C.box((-80, -84, z), (80, 40, z + 14), STRIPE) for z in (-130, -95, -60, -25)]
    return C.Soup.join([body, belly, *stripes])


def paw():
    return C.box((-16, -16, -46), (16, 16, 6), TIGER)


def nothing(like):
    """A single empty triangle in place of a part the tiger does not have."""
    from fs7 import battlemodel as bm
    m = bm.Mesh([(0, 0, 0)] * 3, [bm.Poly("ct", (0, 1, 2), rgb=((0, 0, 0),) * 3, code=0x30)], like.pages)
    raw = m.encode()
    return {'hex': raw.hex(), 'vertices': 3, 'polygons': 1, 'bytes': len(raw), 'about': 'folded away'}


def tiger_dance():
    meshes = {f'{MD_HEAD:#x}': fit('MDANCE', MD_HEAD, tiger_head(), 'Stuffed tiger head'),
              f'{MD_BODY:#x}': fit('MDANCE', MD_BODY, tiger_body(), 'Stuffed tiger body')}
    for at in MD_FEET:
        # Wheels were tried: whichever pair they went on drew as black blobs by its paws. Plain paws read.
        meshes[f'{at:#x}'] = fit('MDANCE', at, paw(), 'Paw')
    for at in MD_EARS:
        like = old_mesh('MDANCE', at)
        meshes[f'{at:#x}'] = K.recoloured(like, lambda p, k: TIGER)
    for at in MD_STALKS + MD_WINGS:
        meshes[f'{at:#x}'] = nothing(old_mesh('MDANCE', at))
    for at in MD_ARMS:
        like = old_mesh('MDANCE', at)
        meshes[f'{at:#x}'] = K.recoloured(like, lambda p, k: TIGER)    # a stripe band read as black mitts
    for at in MD_PAWS:
        meshes[f'{at:#x}'] = fit('MDANCE', at, paw(), 'Paw')
    return {'meshes': meshes}


# -- Discontinued (Game Over, DEATH) ------------------------------------------------------------------------
# FF7's Game Over sends the Reaper across the field; his scythe slashes each
# enemy, they turn red and fade. The scythe becomes a giant rubber stamp: the
# snath its turned wooden shaft and knob, the blade a block with red rubber at
# the business end, so every slash is a stamp slam and the red is the ink.
DEATH_BLADE = 0xA9BC          # the scythe blade and collar, at the snath's top (z about -200)
DEATH_SNATH = 0xA768          # the snath: a rod along z, -194 .. 18
DEATH_SIGIL = 0xD3DC          # the red death sigil on his robe (92x100, 4-bit)
STAMP_WOOD = (150, 96, 50)
STAMP_DARK = (92, 56, 28)
INK = (200, 24, 30)


def stamp_head():
    block = C.box((-170, -120, -360), (170, 120, -200), STAMP_WOOD)
    # A paper label with a red line of print on all four sides: the camera sees it from any angle.
    paper, faces = (236, 226, 196), []
    for side in (-1, 1):            # single quads just proud of the block's faces, facing out
        y, x = 140 * side, 190 * side      # well proud of the block: the PS1 sorts each polygon by depth
        faces += [C.facets(C.quad((-140, y, -330), (140, y, -330), (140, y, -230), (-140, y, -230)), [paper] * 2,
                           (0, 0, -280)),
                  C.facets(C.quad((x, -96, -330), (x, 96, -330), (x, 96, -230), (x, -96, -230)), [paper] * 2,
                           (0, 0, -280)),
                  C.facets(C.quad((-110, y * 1.02, -292), (110, y * 1.02, -292), (110, y * 1.02, -270),
                                  (-110, y * 1.02, -270)), [INK] * 2, (0, 0, -280)),
                  C.facets(C.quad((x * 1.02, -76, -292), (x * 1.02, 76, -292), (x * 1.02, 76, -270),
                                  (x * 1.02, -76, -270)), [INK] * 2, (0, 0, -280))]
    label = C.Soup.join(faces)
    rubber = C.box((-164, -114, -410), (164, 114, -360), INK)
    # The knob at the shaft's other end (the blade and the snath share a frame).
    knob = C.tube([(0, 0, -30), (0, 0, 0), (0, 0, 40), (0, 0, 60)], [22, 46, 42, 14], STAMP_DARK, sides=6)
    return C.Soup.join([block, label, rubber, knob])


def stamp_shaft():
    return C.tube([(0, 0, -194), (0, 0, -20)], [16, 18], STAMP_WOOD, sides=5, caps=False)


def discontinued():
    # The sigil's palette entry 0 is white in FF7: written as a byte patch, or the imprint is a white box.
    return {'code': [palette_patch('DEATH', DEATH_SIGIL, IMPRINT_COLOURS)],
            'meshes': {f'{DEATH_BLADE:#x}': fit('DEATH', DEATH_BLADE, stamp_head(), 'Giant rubber stamp: block, label, red rubber, knob'),
                       f'{DEATH_SNATH:#x}': fit('DEATH', DEATH_SNATH, stamp_shaft(), 'Rubber stamp shaft')}}


# -- Sheet edits: Urban Sombrero (LGIRL) and the Discontinued imprint (DEATH) ----------------------------------
# Written beside catalogue.json and named in peterman.toml's [snap."2-1".textures].

def _sombrero(d, x0, y0, w, h):
    """Side view: an enormous stiff flat brim, a tall tapered crown, a band. 1 charcoal, 2 dark grey (the
    brim's underside), 3 light grey edge and highlight, 4 the band."""
    cx, by = x0 + w / 2, y0 + h * .70
    d.ellipse((x0, by - h * .16, x0 + w, by + h * .18), fill=2)
    d.ellipse((x0 + w * .01, by - h * .2, x0 + w * .99, by + h * .1), fill=1, outline=3, width=max(1, int(w / 80)))
    cb, ct = w * .34, w * .2
    d.polygon([(cx - cb / 2, by - h * .05), (cx - ct / 2, y0 + h * .12), (cx + ct / 2, y0 + h * .12),
               (cx + cb / 2, by - h * .05)], fill=1)
    d.ellipse((cx - ct / 2, y0, cx + ct / 2, y0 + h * .24), fill=1)
    d.polygon([(cx - cb * .36, by - h * .1), (cx - ct * .3, y0 + h * .12), (cx - ct * .12, y0 + h * .12),
               (cx - cb * .2, by - h * .1)], fill=3)
    d.polygon([(cx - cb * .47, by - h * .2), (cx - cb * .44, by - h * .32), (cx + cb * .44, by - h * .32),
               (cx + cb * .47, by - h * .2)], fill=4)


SOMBRERO_COLOURS = [(58, 58, 64), (34, 34, 38), (176, 176, 184), (158, 42, 36)]


LGIRL_SHEET = 0xD28            # LGIRL's 1024x256 4-bit TIM: two pages in one


def _base_file(name):
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        return d.read(f'MAGIC/{name}.BIN')
    finally:
        d.close()


def _bgr15(c):
    r, g, b = c
    return ((r >> 3) | (g >> 3) << 5 | (b >> 3) << 10) or 1 << 10


def urban_sombrero_sheet(path):
    """LGIRL's sheet holds two pages. The left half (4-bit x 0-511) is the pin-up as 8-bit pixels (two nibbles
    each) whose 256-colour palette is the sheet's last row (like GOSPEL's sky, docs/LIMITS.md); the right half
    is 4-bit (the heart, x 512-575) on the TIM's own palette. The pin-up becomes one giant Urban Sombrero
    (8-bit indices 1-4, written into the last row's palette), the hearts small ones (4-bit, `texture_toml`
    recolours the TIM palette)."""
    from PIL import Image, ImageDraw
    from fs7.tim import Tim
    blob = _base_file('LGIRL')
    tim = Tim.parse(blob[LGIRL_SHEET:])
    o = LGIRL_SHEET + tim.img_off
    last = bytearray(blob[o + 255 * 512:o + 256 * 512])           # 256 u16 colours = the 8-bit page's palette
    for i, c in enumerate(SOMBRERO_COLOURS, 1):
        last[2 * i:2 * i + 2] = _bgr15(c).to_bytes(2, 'little')
    big = Image.new('P', (256, 255), 0)
    _sombrero(ImageDraw.Draw(big), 5, 36, 240, 190)
    small = Image.new('P', (512, 255), 0)
    _sombrero(ImageDraw.Draw(small), 7, 4, 50, 34)                 # the hearts: small, high in their cell
    raw = np.asarray(big, np.uint8)
    px = np.zeros((256, 1024), np.uint8)
    px[:255, 0:512:2], px[:255, 1:512:2] = raw & 15, raw >> 4      # the low nibble is the left texel
    px[:255, 512:] = np.asarray(small, np.uint8)
    lb = np.frombuffer(bytes(last), np.uint8)
    px[255, 0::2], px[255, 1::2] = lb & 15, lb >> 4
    im = Image.fromarray(px, 'P')
    im.putpalette([0, 0, 0] + [v for c in SOMBRERO_COLOURS for v in c] + [0] * (768 - 15))
    im.save(path)


def palette_patch(name, at_tim, colours):
    """A checked `code` byte patch writing a 4/8-bit TIM's palette entries 0..n: 0 transparent (0x0000), then
    `colours`, solid. Texture recolours cannot write 0x0000, and some FF7 sheets draw their entry 0."""
    from fs7.tim import Tim
    blob = _base_file(name)
    tim = Tim.parse(blob[at_tim:])
    at = at_tim + tim.clut_off
    raw = b''.join(v.to_bytes(2, 'little') for v in [0] + [_bgr15(c) for c in colours])
    return {'at': hex(at), 'old': blob[at:at + len(raw)].hex(), 'new': raw.hex(),
            'about': f'{name} palette at {at_tim:#x}: entry 0 transparent, 1-{len(colours)} solid'}


IMPRINT_COLOURS = [(200, 24, 30), (120, 10, 16), (250, 240, 230)]


def discontinued_imprint(path):
    """DEATH's red death sigil (92x100) becomes the rubber stamp's imprint."""
    from PIL import Image, ImageDraw
    im = Image.new('P', (92, 100), 0)
    d = ImageDraw.Draw(im)
    d.rectangle((2, 24, 89, 75), outline=1, width=4)
    d.rectangle((8, 30, 83, 69), outline=1, width=1)
    for dx, dy in ((0, 0), (1, 0)):
        d.text((16 + dx, 34 + dy), 'DISCON-', fill=1)
        d.text((19 + dx, 50 + dy), 'TINUED', fill=1)
    im.putpalette([0, 0, 0] + [v for c in IMPRINT_COLOURS for v in c] + [0] * (768 - 12))
    im.save(path)


# -- Burma Story (Death Joker, LV5DETH) ----------------------------------------------------------------------
# Death Joker swallows each ally in an eight-frame sprite (FF7: a red jellyfish
# bubble), then they drop. Peterman has started the Burma story: on each ally
# an EXIT door swings open and slams behind them, and the party is down.
DOOR_COLOURS = [(20, 14, 10), (120, 76, 40), (164, 108, 58), (210, 170, 70), (40, 150, 70), (236, 236, 220),
                (82, 50, 26)]


def walkout_doors(path):
    """LV5DETH's eight frames (4 x 2 cells of 64 x 127, 8bpp): the door opens (0-3), stays open (4) and slams
    (5-7). 1 the dark doorway, 2 the frame, 3 the door, 4 the knob, 5/6 the EXIT sign, 7 the door's edge."""
    from PIL import Image, ImageDraw
    im = Image.new('P', (256, 255), 0)
    d = ImageDraw.Draw(im)
    opening = [0, .35, .7, 1, 1, .8, .4, 0]
    for f, o in enumerate(opening):
        # A door the ally's size in the cell's lower part, so the sprite stands on them rather than filling
        # the close-up.
        x0, y0 = 64 * (f % 4), 127 * (f // 4)
        L, R, T, B = x0 + 16, x0 + 47, y0 + 52, y0 + 126
        d.rectangle((L - 4, T - 4, R + 4, B), fill=2)
        d.rectangle((L, T, R, B), fill=1)
        d.rectangle((L - 2, T - 19, R + 2, T - 7), fill=5)
        for dx in (0, 1):
            d.text((L + 4 + dx, T - 19), 'EXIT', fill=6)
        w = (R - L) * (1 - o)                              # the door, hinged on the left
        if w >= 2:
            sk = 5 * o
            d.polygon([(L, T), (L + w, T + sk), (L + w, B - sk), (L, B)], fill=3)
            d.line([(L + w, T + sk), (L + w, B - sk)], fill=7, width=2)
            if w > 10:
                d.ellipse((L + w - 7, T + 38, L + w - 3, T + 42), fill=4)
    im.putpalette([0, 0, 0] + [v for c in DOOR_COLOURS for v in c] + [0] * (768 - 3 - 3 * len(DOOR_COLOURS)))
    im.save(path)


def texture_toml(stem='peterman'):
    """The [snap."2-1".textures] tables naming the sheets (appended to peterman.toml once)."""
    def hexes(cs):
        return '[' + ', '.join('"#%02x%02x%02x"' % c for c in cs) + ']'
    out = ''
    for tim, png, colours in [('LGIRL.BIN/000d28-1024x256-4bpp.png', 'urban-sombrero.png', SOMBRERO_COLOURS),
                              ('DEATH.BIN/00d3dc-92x100-4bpp.png', 'discontinued-imprint.png', IMPRINT_COLOURS),
                              ('LV5DETH.BIN/0005e0-256x255-8bpp.png', 'walkout-doors.png', DOOR_COLOURS)]:
        out += f'\n[[snap."2-1".textures.paste]]\ntim = "{tim}"\nat = [0, 0]\nimage = "{stem}/{png}"\n'
        if tim.startswith('LGIRL'):     # DEATH's and LV5DETH's palettes are checked byte patches (palette_patch)
            out += f'\n[[snap."2-1".textures.recolour]]\ntim = "{tim}"\ncolours = {hexes(colours)}\nopaque = true\n'
    return out


LV5_BACKDROP = 0x10868         # the flat square behind the bubbles: red; near black instead


LV5_SHEET = 0x5E0             # the bubble sheet's TIM (8-bit, one 256-entry palette)


def burma_story():
    """The backdrop recoloured; the sheet's palette entries 0-7 written as a checked byte patch (entry 0 is a
    drawn pink in FF7, so the door's empty cells drew as cream boxes)."""
    like = old_mesh('LV5DETH', LV5_BACKDROP)
    return {'meshes': {f'{LV5_BACKDROP:#x}': K.recoloured(like, lambda p, k: (8, 6, 4))},
            'code': [palette_patch('LV5DETH', LV5_SHEET, DOOR_COLOURS)]}


def outcomes():
    return {'TSOL': safari(), 'TOYBOX': free_gift(), 'MDANCE': tiger_dance(), 'DEATH': discontinued(),
            'LV5DETH': burma_story()}
