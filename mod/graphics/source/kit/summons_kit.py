"""Summon cameos on FF7's summon creatures (T177): each creature recoloured to its cameo's
brief palette (CA-60/61) with creatures.repalette, FF7's forms and shading kept.

    uv run python mod/graphics/source/kit/summons_kit.py [names]
then: uv run fs7 model intake out/<branch>/kit/summon-<name>.glb --as summon/<name>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from creatures import kit, repalette  # noqa: E402

from fs7 import config, tasks  # noqa: E402
from fs7.modelkit import preview  # noqa: E402

PALETTES = {   # FF7 summon -> the cameo's palette (mod/summons/*.toml, CA-60/61 briefs)
    "shiva": [(110, 80, 56), (52, 60, 100), (170, 200, 230), (244, 246, 250)],          # Alton: tweed, navy, frost
    "ifrit": [(150, 154, 162), (230, 120, 40), (246, 246, 244)],                         # Soup Nazi: steel, soup, chef
    "ramuh": [(140, 128, 110), (190, 40, 40), (220, 180, 80)],                           # Jackie Chiles: taupe, red, gold
    "titan": [(100, 70, 46), (128, 34, 40), (182, 158, 118), (200, 206, 214)],           # Frank: earth, maroon, khaki
    "odin": [(40, 40, 46), (70, 70, 76), (150, 120, 80)],                                # Bookman: iron, raincoat, spines
    "leviathan": [(80, 96, 116), (70, 140, 120), (236, 236, 230)],                        # The Whale
    "bahamut": [(150, 100, 140), (190, 80, 40), (246, 240, 236)],                         # Estelle
    "alexander": [(90, 30, 30), (120, 66, 40), (220, 180, 80)],                           # Mr. Stein
    "phoenix": [(70, 40, 26), (120, 220, 170), (240, 250, 244)],                          # Junior Mint
    "neo-bahamut": [(90, 50, 130), (240, 240, 246)],                                      # Neo Estelle
    "hades": [(110, 70, 40), (220, 120, 40), (200, 40, 40)],                              # Merv Set
    "typhon": [(60, 200, 90), (230, 180, 70)],                                            # Bad Lighting
    "bahamut-zero": [(16, 16, 24), (130, 80, 190), (246, 246, 250)],                      # Estelle ZERO
}


def build(name: str):
    k = kit(f"summon/{name}")
    repalette(k, PALETTES[name])
    glb = config.OUT / tasks.channel() / "kit" / f"summon-{name}.glb"
    k.write(glb, {"recipe": "mod/graphics/source/kit/summons_kit.py", "subject": name})
    preview.sheet(glb, "summon", glb.with_suffix(".png"), title=f"summon {name}", views=2)
    return glb


if __name__ == "__main__":
    for n in sys.argv[1:] or PALETTES:
        try:
            print(n, build(n))
        except Exception as e:
            print(n, "FAILED", type(e).__name__, str(e)[:160])


# the Reality Tour (Knights of the Round): a guest on each knight, KNIGHT2-14 (storyboard
# mod/concept/briefs/CA-61-reality-tour-storyboard.md, palettes from the CA-61 guest briefs)
DARK, WHITE = (40, 40, 46), (236, 234, 226)
GUESTS = {
    "KNIGHT2": ("maitre-d", dict(torso=(150, 146, 170), shirt=(170, 150, 210), legs=(150, 146, 170), feet=DARK,
                                 head=dict(face="lean", hair="slick", hair_colour=(30, 26, 26)))),
    "KNIGHT3": ("low-talker", dict(roles={"head": 3, "chest": 2}, torso=(50, 50, 62), shirt=(236, 230, 210), legs=(50, 50, 62), feet=DARK,
                                   head=dict(face="oval", hair="shoulder", hair_colour=(140, 70, 40)))),
    "KNIGHT4": ("close-talker", dict(torso=(176, 92, 50), shirt=(160, 190, 226), legs=(90, 80, 72), feet=DARK,
                                     head=dict(face="long", hair="wavy", hair_colour=(150, 110, 70)))),
    "KNIGHT5": ("sidler", dict(torso=DARK, shirt=WHITE, legs=DARK, feet=DARK,
                               head=dict(face="oval", hair="short", hair_colour=(110, 72, 44)))),
    "KNIGHT6": ("double-dipper", dict(torso=(110, 76, 50), shirt=(160, 190, 226), legs=(110, 76, 50), feet=DARK,
                                      head=dict(face="round", hair="curly", hair_colour=(180, 90, 50)))),
    "KNIGHT7": ("re-gifter", dict(torso=(190, 40, 40), shirt=(40, 130, 70), legs=(60, 60, 70), feet=DARK,
                                  head=dict(face="oval", hair="short", hair_colour=(220, 190, 110)))),
    "KNIGHT8": ("bubble-boy", dict(torso=(120, 200, 210), shirt=WHITE, legs=(110, 140, 190), feet=(210, 180, 140),
                                   head=dict(face="round", hair="short", hair_colour=(120, 80, 50)))),
    "KNIGHT9": ("rye-lady", dict(torso=(190, 150, 100), legs=(120, 90, 60), feet=(110, 70, 40),
                                 head=dict(face="long", hair="bouffant", hair_colour=(214, 210, 200)))),
    "KNIGHT10": ("rabbi", dict(torso=(30, 30, 34), shirt=WHITE, legs=(30, 30, 34), feet=DARK,
                               head=dict(face="oval", hair="short", hair_colour=(30, 30, 30), glasses=(20, 20, 20),
                                         beard="short"))),
    "KNIGHT11": ("babu", dict(torso=(70, 48, 42), shirt=WHITE, shirt_width=.06, legs=(56, 52, 54), feet=DARK,
                              skin=(186, 128, 88), head=dict(face="round", hair="short", hair_colour=(30, 26, 26),
                                                             moustache=True, skin=(186, 128, 88)))),
    "KNIGHT12": ("bania", dict(torso=(120, 136, 160), shirt=(30, 30, 34), legs=(120, 136, 160), feet=DARK,
                               head=dict(face="round", hair="short", hair_colour=(150, 80, 50)))),
    "KNIGHT13": ("mickey", dict(roles={"head": 3, "chest": 2}, torso=(112, 116, 92), shirt=(80, 110, 170), legs=(56, 54, 60), feet=DARK,
                                head=dict(face="square", hair="slick", hair_colour=(96, 62, 40), beard="short"))),
    "KNIGHT14": ("poppie", dict(roles={"head": 2, "chest": 29}, torso=(226, 150, 170), shirt=WHITE, shirt_width=.2,
                                legs=(70, 66, 70), feet=DARK,           # the giant: a head to match his size
                                head=dict(face="round", hair="wavy", hair_colour=(150, 146, 140), scale=4.0))),
}


# every knight (3, 13 and the giant 14 name their head bones)
READY = ["KNIGHT2", "KNIGHT3", "KNIGHT4", "KNIGHT5", "KNIGHT6", "KNIGHT7", "KNIGHT8", "KNIGHT9", "KNIGHT10", "KNIGHT11",
         "KNIGHT12", "KNIGHT13", "KNIGHT14"]


def build_knight(file: str):
    from kit_people import person
    who, spec = GUESTS[file]
    k = person(dict(spec, asset="summon/knights", file=f"{file}.LZS", paint_hands=False))
    glb = config.OUT / tasks.channel() / "kit" / f"summon-knights-{file}-{who}.glb"
    k.write(glb, {"recipe": "mod/graphics/source/kit/summons_kit.py", "subject": who})
    preview.sheet(glb, "summon", glb.with_suffix(".png"), title=f"{file} {who}", views=2)
    return glb
