"""The named NPC cast on the model kit (T169): each a short spec (kit_people.person) from its
concept brief (mod/concept/briefs/CA-2x-*.toml): costume colours, head and proportions.

    uv run python mod/graphics/source/kit/npcs.py                # every NPC: out/<branch>/kit/<id>.glb + look sheets
    uv run python mod/graphics/source/kit/npcs.py mickey bob     # some of them
    uv run python mod/graphics/source/kit/npcs.py --battle       # their story-boss battle models
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kit_people import person  # noqa: E402

from fs7 import config, tasks  # noqa: E402
from fs7.modelkit import preview  # noqa: E402

BLACK, WHITE, CREAM = (34, 32, 34), (236, 234, 226), (226, 214, 186)
DARK_HAIR, BROWN_HAIR, GREY_HAIR, WHITE_HAIR = (46, 32, 26), (96, 62, 40), (140, 138, 136), (220, 220, 226)
NAVY, CHARCOAL, GREY = (52, 56, 92), (66, 66, 72), (128, 128, 134)
SHORT_LEGS = {16: .55, 17: .55, 20: .55, 21: .55}

SPECS = {
    # The Human Fund (AVALANCHE)
    "mickey": dict(asset="mickey/field/BIGGS", torso=(112, 116, 92), shirt=(80, 110, 170), legs=(56, 54, 60), feet=BLACK,
                   stretch=SHORT_LEGS,
                   head=dict(face="square", hair="slick", hair_colour=BROWN_HAIR, beard="short", scale=2.15)),
    "babu": dict(asset="babu/field/WEDGE", torso=(70, 48, 42), shirt=WHITE, shirt_width=.06, legs=(56, 52, 54), feet=BLACK,
                 skin=(186, 128, 88),
                 head=dict(face="round", hair="short", hair_colour=DARK_HAIR, moustache=True, skin=(186, 128, 88))),
    "sidra": dict(asset="sidra/field/JESSIE", torso=BLACK, legs=BLACK, feet=BLACK,
                  head=dict(face="oval", hair="shoulder", hair_colour=(70, 44, 30), lips=(180, 70, 70))),
    # the Turks
    "bob": dict(asset="bob/field/RENO", torso=(38, 34, 36), shirt=(110, 116, 74), legs=(50, 48, 54), feet=BLACK,
                head=dict(face="lean", hair="slick", hair_colour=(30, 26, 26))),
    "cedric": dict(asset="cedric/field/RUDE", torso=(118, 120, 124), shirt=(120, 150, 200), legs=(56, 56, 62), feet=BLACK,
                   head=dict(face="oval", hair="receding", hair_colour=(150, 130, 104), glasses=(130, 90, 50))),
    "mulva": dict(asset="mulva/field/ELENA", torso=(48, 54, 96), shirt=(150, 160, 220), legs=(48, 54, 96), feet=BLACK,
                  head=dict(face="oval", hair="shoulder", hair_colour=(120, 70, 44), lips=(190, 90, 90))),
    "puddy": dict(asset="puddy/field/TSENG", torso=(36, 36, 42), shirt=WHITE, legs=(36, 36, 42), feet=BLACK,
                  head=dict(face="square", hair="wavy", hair_colour=DARK_HAIR)),
    # Vandelay Industries (Shinra)
    "president-vandelay": dict(asset="president-vandelay/field/PRESIDENT-SHINRA", torso=(44, 48, 82), shirt=(200, 40, 40),
                               shirt_width=.02, legs=(44, 48, 82), feet=BLACK,
                               head=dict(face="round", hair="bald_fringe", hair_colour=GREY_HAIR, moustache=True,
                                         skin=(236, 160, 130))),
    "mr-pitt": dict(asset="mr-pitt/field/RUFUS", torso=(232, 230, 224), shirt=(200, 200, 206), legs=(226, 224, 218),
                    feet=(200, 196, 190), head=dict(face="long", hair="slick", hair_colour=WHITE_HAIR)),
    "whatley": dict(asset="whatley/field/HOJO", torso=(236, 236, 236), shirt=(40, 44, 60), legs=(120, 108, 92),
                    feet=(90, 60, 40), head=dict(face="oval", hair="wavy", hair_colour=(140, 70, 40))),
    "bookman": dict(asset="bookman/field/HEIDEGGER", torso=(70, 70, 76), shirt=WHITE, shirt_width=.02, legs=(48, 48, 54),
                    feet=BLACK, head=dict(face="long", hair="wavy", hair_colour=GREY_HAIR, brows=(110, 110, 110))),
    "kruger": dict(asset="kruger/field/PALMER", torso=(200, 160, 60), shirt=WHITE, legs=(110, 84, 60), feet=(90, 60, 40),
                   head=dict(face="round", hair="bald_fringe", hair_colour=(196, 170, 120))),
    "lippman": dict(asset="lippman/field/REEVE", torso=(66, 66, 72), shirt=(160, 190, 226), legs=(66, 66, 72), feet=BLACK,
                    head=dict(face="oval", hair="bald_fringe", hair_colour=(170, 160, 140))),
    "sue-ellen": dict(asset="sue-ellen/field/SCARLET", torso=(180, 30, 40), legs=(180, 30, 40), feet=(180, 30, 40),
                      hands=(180, 30, 40),
                      head=dict(face="oval", hair="shoulder", hair_colour=(110, 70, 44), lips=(200, 40, 50))),
    "maestro": dict(asset="maestro/field/CORNEO", torso=BLACK, shirt=WHITE, shirt_width=.03, legs=BLACK, feet=BLACK,
                    head=dict(face="lean", hair="ponytail", hair_colour=GREY_HAIR)),
    # family and others
    "mrs-ross": dict(asset="mrs-ross/field/ELMYRA", torso=(120, 120, 126), shirt=(30, 90, 60), legs=(50, 50, 56), feet=BLACK,
                     head=dict(face="long", hair="shoulder", hair_colour=(196, 110, 70), lips=(190, 40, 50))),
    "estelle": dict(asset="estelle/field/SHERA", torso=(150, 100, 140), shirt=(200, 140, 170), legs=(90, 80, 90),
                    feet=(110, 70, 60), head=dict(face="round", hair="bouffant", hair_colour=(190, 80, 40), lips=(200, 40, 50))),
    "bania": dict(asset="bania/field/ZACK", trim={"chest": .45}, torso=(120, 136, 160), shirt=(200, 200, 210), legs=(120, 136, 160), feet=BLACK,
                  head=dict(face="round", hair="short", hair_colour=(150, 80, 50))),
    "davola": dict(asset="davola/field/ZANGAN", torso=(34, 34, 38), legs=(80, 100, 140), feet=BLACK,
                   head=dict(face="lean", hair="slick", hair_colour=(220, 200, 140), skin=(240, 210, 190))),
    "lloyd": dict(asset="lloyd/field/DYNE", torso=(120, 120, 120), shirt=(210, 206, 196), legs=(110, 110, 110),
                  feet=(220, 190, 160), head=dict(face="square", hair="curly", hair_colour=DARK_HAIR)),
    "poppie": dict(asset="poppie/field/BUGENHAGEN", roles=dict(head=3, chest=2, **{"upperarm.L": 6, "forearm.L": 7,
                   "upperarm.R": 10, "forearm.R": 11, "thigh.L": 13, "shin.L": 14, "thigh.R": 16, "shin.R": 17}),
                   torso=(226, 150, 170), shirt=WHITE, shirt_width=.08, legs=(70, 66, 70), feet=BLACK,
                   extras=[lambda k: k.paint(k.bones(18), (200, 204, 212), floor=.7)],     # his orb: a silver cloche
                   head=dict(face="round", hair="wavy", hair_colour=(150, 146, 140))),
    # the Wutai pagoda guests (Gorky, Shake, Chekhov, Staniv) and Kramer's father (Godo)
    "jimmy": dict(asset="jimmy/field/GORKY", torso=(236, 236, 236), shirt=(200, 40, 50), legs=(60, 80, 160),
                  feet=(236, 236, 236), sleeves=False,
                  head=dict(face="long", hair="short", hair_colour=DARK_HAIR)),
    "ping": dict(asset="ping/field/SHAKE", torso=(60, 80, 130), shirt=(150, 150, 100), legs=(70, 90, 140),
                 feet=(220, 220, 220), skin=(232, 190, 150),
                 head=dict(face="lean", hair="short", hair_colour=(20, 18, 20), skin=(232, 190, 150))),
    "sid-fields": dict(asset="sid-fields/field/CHEKHOV", torso=(110, 76, 50), shirt=(220, 214, 196), legs=(120, 120, 130),
                       feet=(90, 60, 50), head=dict(face="round", hair="bouffant", hair_colour=WHITE_HAIR, moustache=True,
                                                     brows=(200, 200, 200))),
    "mr-wilhelm": dict(asset="mr-wilhelm/field/STANIV", torso=(140, 130, 116), shirt=(236, 236, 236), shirt_width=.02,
                       legs=(140, 130, 116), feet=BLACK,
                       head=dict(face="round", hair="bald_fringe", hair_colour=WHITE_HAIR, skin=(236, 166, 136))),
    "kramers-father": dict(asset="kramers-father/field/GODO", torso=(40, 38, 40), legs=(40, 38, 40), feet=BLACK,
                           silhouette=True, skin=(46, 40, 40), hands=(46, 40, 40), stretch={16: 1.1, 17: 1.1, 20: 1.1, 21: 1.1},
                           head=dict(face="long", hair="curly", hair_colour=(30, 28, 28), skin=(46, 40, 40),
                                     brows=(30, 28, 28), lips=(40, 36, 36))),
}


# their story-boss battle models: the same costume and head on FF7's enemy model
# costume variants (T202): the same person on FF7's other models of that character
def _variant(base: str, asset: str, **head) -> dict:
    v = dict(SPECS[base], asset=asset)
    if head:
        v["head"] = dict(v["head"], **head)
    return v


SPECS.update({
    "bania-nosword": _variant("bania", "bania/field/ZACK-NOSWORD"),
    "bania-sword": _variant("bania", "bania/field/ZACK-SWORD"),
    "sidra-train": _variant("sidra", "sidra/field/JESSIE-TRAIN"),
    "bob-b": _variant("bob", "bob/field/RENO-B"),
    "whatley-young": _variant("whatley", "whatley/field/HOJO-YOUNG", hair_colour=(110, 60, 36)),
    "lloyd-young": _variant("lloyd", "lloyd/field/DYNE-YOUNG"),
})

BATTLE = {"bob": "bob/battle/ENEMY048", "cedric": "cedric/battle/ENEMY128", "mulva": "mulva/battle/ENEMY296",
          "mr-pitt": "mr-pitt/battle/ENEMY068", "lloyd": "lloyd/battle/ENEMY111", "kruger": "kruger/battle/ENEMY164",
          "whatley": "whatley/battle/ENEMY305"}
# not here: the Wutai guests' battle forms (Gorky, Shake, Chekhov, Staniv, Godo) are FF7 monsters that need
# their own creature designs (CA-46 briefs), not a costume on the monster's body


def build(name: str, battle: bool = False):
    spec = dict(SPECS[name])
    if battle:
        spec["asset"] = BATTLE[name]
    k = person(spec)
    out = config.OUT / tasks.channel() / "kit"
    glb = out / f"{name}-{spec['asset'].split('/')[1]}-{spec['asset'].split('/')[2]}.glb"
    info = k.write(glb, {"recipe": "mod/graphics/source/kit/npcs.py", "subject": name})
    preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"{name} (kit)")
    return glb, info["triangles"]


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--battle"] or (BATTLE if "--battle" in sys.argv else SPECS)
    for name in names:
        try:
            print(name, *build(name, "--battle" in sys.argv))
        except Exception as e:               # keep going; report which spec needs work
            print(name, "FAILED", type(e).__name__, str(e)[:200])
