"""The named cast in the maps' BSX files (T089): which map model is which character.

Every map's FIELD/<MAP>.BSX carries its own copy of each NPC on it (a party
member's bones and parts are in its BCX instead), so re-casting Biggs means
replacing model 04 of MD1STIN.BSX, model 02 of MD1_1.BSX … 21 copies, each as
`mod/models/field/<MAP>-<NN>.glb` (fieldmodel/mod.py). `COSTUMES` lists them:
one entry per character and costume, with its face id (low byte of the BSX
model id: the eyes and mouth in FIELD.TDB), its mesh signature (`signature`:
sha1 of the parts' mesh bytes; copies of one model have the same) and every
map model instance with that face and signature, the representative first.

Identified from the entity names that load each model (CHAR in the field
scripts), the speaker names on the lines those entities show, where they
appear in the story, and a render of each (out/task-T089/; the table is in
docs/STUDIO.md "Named cast in the maps"). Scope (GAME_DESIGN §9.9): the
named cast mod/cast.toml re-casts and docs/ART_PLAN.md §C sheets, the
characters the board already has (review.CAST), and the party members'
costume, flashback and close-up models (BSX copies with character byte 0, so
the BCX import doesn't reach them), and FF7's chocobos, every one a giant
chicken now (docs/AIR_BUD.md "The chickens", T564: the bird, the Gold Saucer's
fat mascot suit, the carriage bird). Crowds, generic townsfolk and the people
who keep FF7's look (Marlene, Dio, Priscilla, Lucrecia, Gast, Cloud's
mother, Ifalna) are not listed.

`python -m fs7.fieldmodel.cast` scans disc 1 again and checks the table
against it (tests/test_fieldcast.py does too); `--list` prints every instance.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, replace

from .psx import Model, ModelFile, _mesh_bytes

NO_FACE = 0x21          # face ids from here on have no FIELD.TDB eyes and mouth (scene.NO_FACE)


@dataclass(frozen=True)
class Npc:
    """A named character on the board only through field models (no battle model, not in review.PEOPLE)."""
    key: str
    name: str
    ff7: str
    priority: str
    chapter: int | None
    concept: str                     # docs/ART_PLAN.md sheet id (CA-21): its briefs' concept card


NPCS = (
    Npc("mickey", "Mickey", "Biggs", "P1", 1, "CA-21"),
    Npc("babu", "Babu", "Wedge", "P1", 1, "CA-21"),
    Npc("sidra", "Sidra", "Jessie", "P1", 1, "CA-21"),
    Npc("mrs-ross", "Mrs. Ross", "Elmyra", "P1", 3, "CA-22"),
    Npc("puddy", "Puddy", "Tseng", "P1", 3, "CA-23"),
    Npc("maestro", "Don Maestro", "Don Corneo", "P2", 4, "CA-24"),
    Npc("president-vandelay", "President Vandelay", "President Shinra", "P2", 5, "CA-25"),
    Npc("bookman", "Bookman", "Heidegger", "P2", 5, "CA-27"),
    Npc("sue-ellen", "Sue Ellen", "Scarlet", "P2", 5, "CA-27"),
    Npc("lippman", "Lippman", "Reeve", "P2", 7, "CA-27"),
    Npc("bania", "Bania", "Zack", "P2", 6, "CA-28"),
    Npc("davola", "Davola", "Zangan", "P3", 6, "CA-29"),
    Npc("poppie", "Poppie", "Bugenhagen", "P2", 8, "CA-29"),
    Npc("estelle", "Estelle", "Shera", "P2", 9, "CA-29"),
)


@dataclass(frozen=True)
class Costume:
    subject: str                     # board subject: a review.PEOPLE key (jerry, bob…) or an NPCS key
    key: str                         # the asset is <subject>/field/<key>
    label: str                       # who or what it shows
    face: int
    sigs: tuple[str, ...]            # mesh signatures (12 hex digits); one, except for SEPHIROTH-FIRE
    instances: tuple[str, ...]       # MAP-NN, the representative first (renders, template)
    priority: str | None = None      # default: the subject's
    chapter: int | None = None
    note: str = ""

    @property
    def id(self) -> str:
        return f"{self.subject}/field/{self.key}"

    @property
    def rep(self) -> str:
        return self.instances[0]

    @property
    def maps(self) -> list[str]:
        return sorted({i.rsplit("-", 1)[0] for i in self.instances})


def _c(subject: str, key: str, label: str, face: int, sigs: str, instances: str, **kw) -> Costume:
    return Costume(subject, key, label, face, tuple(sigs.split()), tuple(instances.split()), **kw)


COSTUMES = (
    # party members' costume, flashback and close-up models: BSX models with character byte 0,
    # which the BCX import doesn't touch
    _c('jerry', 'CLOUD-DRESS', 'in the Wall Market dress', 0, '319981356b38',
       "COLNE_1-04 COLNE_2-05 COLNE_3-03 COLNE_4-04 COLNE_5-07 COLNE_6-05 MKTINN-02 MKTPB-04 MKT_IA-09 "
       "MKT_M-02 MKT_MENS-02 MKT_S1-02 MKT_S2-01 MKT_S3-02 MKT_W-04 MRKT1-04 MRKT2-02 MRKT3-08 MRKT4-03",
       priority='P1', chapter=4, note='the puffy-shirt costume (CA-10-jerry-puffy-shirt)'),
    _c('jerry', 'CLOUD-SWORD', 'sword drawn (story scenes)', 0, '1c1b41569596',
       "ANCNT2-01 BLACKBG4-00 BLACKBG4-01 BLACKBG4-03 CLSIN2_1-09 LAS4_4-00 MD0-04 MDS7ST33-01 MIDGAL-01 "
       "NVMKIN32-00 ONNA_4-02 ONNA_52-02"),
    _c('jerry', 'CLOUD-CLOSEUP', 'close-up model (airship deck, Midgar)', 0, 'ea6c0bf40edf',
       "FSHIP_12-00 MD8_5-01"),
    _c('jerry', 'CLOUD-TRAIN', "close-up on the train (Jessie's Midgar model)", 33, '1a2ae749a9ea',
       "ROOTMAP-00",
       priority='P1', chapter=1),
    _c('jerry', 'CLOUD-TROOPER', 'as a Shinra trooper (the true flashback)', 0, '926541343cc4',
       "NIVGATE2-08 BLACKBGD-01 NIVGATE4-00 NVMKIN1-09 NVMKIN22-10 SININB34-00 SININB35-00 SININB36-00 "
       "ZTRUCK-01",
       priority='P2', chapter=13),
    _c('jerry', 'CLOUD-TROOPER-HELMET', 'as a Shinra trooper, helmet in hand', 0, 'e5e64c14ae5c',
       "TRACKIN2-00 NVMKIN32-05",
       priority='P2', chapter=13),
    _c('jerry', 'CLOUD-KID', 'as a boy (Nibelheim flashbacks)', 0, 'f81df8f63cd9',
       "NIV_TI3-02 JTEMPLB-01 JTEMPLC-01 MTNVL2-09 MTNVL3-09 NIV_TI4-03 WHITEBG1-05 WHITEBG3-05 ZMIND3-06",
       priority='P2', chapter=6, note='young Jerry (CA-10-jerry-flashback)'),
    _c('jerry', 'CLOUD-TEEN', 'at fourteen (the water tower)', 0, '08e6e863949c',
       "NIVL_E1-02 NIVL_E2-02",
       priority='P2', chapter=6, note='young Jerry (CA-10-jerry-flashback)'),
    _c('jerry', 'CLOUD-BIKE', 'on the motorbike', 0, 'f3468a912997',
       "BLACKBGB-02"),
    _c('jerry', 'CLOUD-WHEELCHAIR', 'in the wheelchair (Mideel)', 0, 'fb70996611d4',
       "ITHOS-09",
       priority='P2', chapter=13),
    _c('susan', 'AERIS-BASKET', 'with her flower basket (first meeting)', 1, '91f193f03f28',
       "MD8_2-01",
       chapter=1),
    _c('susan', 'AERIS-DRESS', 'in the Wall Market dress', 1, '516421a41e00',
       "COLNE_1-05 BLACKBG2-03 BLACKBG4-02 BLACKBG4-09 COLNE_2-06 COLNE_4-06 COLNE_5-09 COLNE_6-06 MKT_S1-03 "
       "MRKT2-03",
       chapter=4),
    _c('susan', 'AERIS-GIRL', "as a girl (Elmyra's story)", 1, 'f07834c9fedc',
       "EALIN_1-06 EALIN_12-06",
       priority='P3', chapter=3),
    _c('susan', 'AERIS-KID', "as a small child (Elmyra's story)", 1, 'ae5e0a6ea55b',
       "EALIN_1-07 EALIN_12-07 MDS7ST32-08",
       priority='P3', chapter=3),
    _c('george', 'BARRET-SAILOR', 'in the sailor disguise (cargo ship)', 2, '932ed18e7b6f',
       "SHIP_1-11 BLACKBG2-02 DELINN-05 JUNONL1-05 SHIP_2-02",
       priority='P2', chapter=5),
    _c('george', 'BARRET-YOUNG', 'before the gun arm (Corel flashback)', 2, '1f3e0d0d63ab',
       "COREL1-00 CORELIN-02 MTCRL_3-03",
       priority='P2', chapter=7),
    _c('george', 'BARRET-CLOSEUP', 'close-up model (airship deck, Midgar)', 2, '00f873708ad4',
       "FSHIP_12-08 MD8_5-03"),
    _c('elaine', 'TIFA-GUIDE', 'as the Mt. Nibel guide (Nibelheim flashback)', 3, 'ef3f6e245769',
       "MTNVL2-04 BLACKBG4-04 BLACKBG4-12 BLACKBG4-13 MTNVL3-04 MTNVL4-04 MTNVL5-04 MTNVL6B-04 NIVGATE2-07 "
       "NIVL-02 NVDUN2-04 NVDUN3-04 NVDUN31-04 NVMKIN1-04 NVMKIN21-04 NVMKIN22-04",
       priority='P2', chapter=6, note='young Elaine (CA-12-elaine-young)'),
    _c('elaine', 'TIFA-GUIDE-SWORD', "as the guide, with Sephiroth's sword (the reactor)", 3, '445278eddd9d',
       "NVMKIN21-05",
       priority='P2', chapter=6),
    _c('elaine', 'TIFA-KID', 'as a girl (Nibelheim flashbacks)', 3, 'a9764e00095c',
       "MTNVL2-08 MTNVL3-08 NIVL_E1-03 NIVL_E2-03 NIV_TI3-03 NIV_TI4-04 WHITEBG1-04 WHITEBG3-04",
       priority='P2', chapter=6, note='young Elaine (CA-12-elaine-young)'),
    _c('elaine', 'TIFA-DRESS', 'in the Wall Market dress', 3, '31b2b211cae0',
       "COLNE_4-05 BLACKBG2-01 COLNE_5-08 COLNE_6-07",
       priority='P2', chapter=4, note='the audition dress (CA-12-elaine-audition-dress)'),
    _c('elaine', 'TIFA-CLOSEUP', 'close-up model (airship deck, Midgar)', 3, '372806d7ac5a',
       "FSHIP_12-02 MD8_5-02"),
    _c('lil-jerry', 'RED-SAILOR', 'on two legs in the sailor disguise (cargo ship)', 33, '1163609ad516',
       "SHIP_1-10",
       chapter=5),
    _c('lil-jerry', 'RED-CLOSEUP', 'close-up model (Midgar)', 4, '1c1d4f4fe480',
       "MD8_5-04"),
    _c('frank', 'CID-ROCKET', 'without his goggles (Rocket Town, the rocket)', 32, 'b9fcc5348276',
       "RCKTIN2-02 RCKTIN5-08 RCKTIN6-08",
       chapter=9, note='the script calls him ycid'),
    _c('frank', 'CID-CLOSEUP', 'close-up model (airship deck, Midgar)', 5, '92b81780267b',
       "FSHIP_12-09 MD8_5-05"),
    _c('kramer', 'YUFFIE-DISGUISE', 'in disguise (Junon, disc 2)', 6, 'efed80650cd4',
       "JUNONE2-05"),
    _c('kramer', 'YUFFIE-CLOSEUP', 'close-up model (airship deck)', 6, '8cc8cdf53d9c',
       "FSHIP_12-05"),
    _c('uncle-leo', 'VINCENT-TURK', 'as a Turk (his past)', 28, 'ade5b596cffb',
       "NIVGATE3-00 BLACKBG4-07 BLACKBG4-11 NIVL_4-00 SININB33-00"),
    # the named cast
    _c('newman', 'SEPHIROTH', 'Sephiroth', 21, '4382aae0ee6a',
       "NIVL-03 ANCNT3-02 BLACKBG5-04 LASTMAP-08 MTNVL2-05 MTNVL3-05 MTNVL4-05 MTNVL5-06 MTNVL6B-05 "
       "NIVGATE-08 NIVGATE2-02 NIVINN_2-04 NIVL_B1-01 NIVL_B12-01 NIVL_B22-08 NVDUN2-05 NVDUN3-05 NVDUN31-05 "
       "NVMKIN1-07 NVMKIN21-06 NVMKIN31-01 NVMKIN32-02 SHPIN_3-06 SININB2-11 SININB41-01 SININB42-03 "
       "SININB51-01 SLFRST_1-04 TRACKIN-02 TRACKIN2-02 TRNAD_1-08 TRNAD_51-11"),
    _c('newman', 'SEPHIROTH-MASAMUNE', 'Sephiroth, sword drawn', 21, 'e9378918a3c4',
       "KURO_8-11 BLACKBG2-06 JTEMPLB-10 JTEMPLC-10 KURO_3-12 KURO_8-12 KURO_9-09 KURO_9-10 LOST2-08 "
       "MDS7PB_1-11 NIVGATE-13 NIVL_B2-01 NVMKIN21-07 NVMKIN22-05 NVMKIN32-01 TRNAD_4-09"),
    _c('newman', 'SEPHIROTH-FIRE', 'Sephiroth in the Nibelheim fire (close-up, sword drawn)', 21,
       'a39a248483de 06e35f56c903',
       "NVMKIN22-06 BLACKBG3-08 NVMKIN1-08",
       note='two meshes (the arms differ) on one skeleton'),
    _c('newman', 'SEPHIROTH-BOOK', 'Sephiroth reading (the mansion library)', 21, '2bca111f8280',
       "SININB31-01 SININB41-02"),
    _c('bania', 'ZACK', 'Zack', 9, 'c77e0071c39d',
       "NIVGATE2-06 BLACKBGD-02 MIDGAL-03 NIVGATE-12 NIVGATE4-01 NIVL_B1-05 NIVL_B12-05 NVDUN3-07 "
       "NVMKIN22-07 SININB34-02 TRACKIN2-01"),
    _c('bania', 'ZACK-NOSWORD', 'Zack, no sword (the escape, the last stand)', 9, '9ca3ecf996c5',
       "ZTRUCK-02 MIDGAL-04 SININB34-01 SININB35-01 SININB36-01"),
    _c('bania', 'ZACK-SWORD', 'Zack, sword drawn', 9, 'deadb40b257c',
       "MIDGAL-02 SININB34-03"),
    _c('mickey', 'BIGGS', 'Biggs', 13, '53252daddd2a',
       "MD1STIN-04 4SBWY_6-01 5MIN1_1-05 CARGOIN-02 MD1_1-02 MD1_2-01 MD8_1-02 MD8_4-02 MDS5_3-04 MDS7-05 "
       "MDS7PB_1-04 MDS7PB_2-03 MDS7PLR1-04 MDS7PLR2-04 MDS7ST3-03 NMKIN_1-06 NRTHMK-02 PILLAR_1-01 TIN_1-03 "
       "TIN_2-03 WHITEBG2-05"),
    _c('babu', 'WEDGE', 'Wedge', 18, 'c89c96bc3dd1',
       "MD1STIN-06 4SBWY_5-01 CARGOIN-03 MD1_1-04 MD1_2-03 MD8_1-04 MD8_4-04 MDS7-04 MDS7PB_1-05 MDS7PB_2-04 "
       "MDS7PLR1-05 MDS7PLR2-02 MDS7ST3-04 NRTHMK-04 TIN_1-05 TIN_2-04 WHITEBG2-04"),
    _c('sidra', 'JESSIE', 'Jessie', 12, '7fffcac143d8',
       "MD1STIN-05 4SBWY_3-01 BLACKBG1-08 CARGOIN-04 DUMMY-07 ELEVTR1-02 MD1_1-03 MD1_2-02 MD8_1-03 MD8_4-03 "
       "MDS7-03 MDS7PB_1-03 MDS7PB_2-05 MDS7PLR1-06 MDS7PLR2-05 MDS7ST3-05 NMKIN_1-07 NMKIN_2-01 NMKIN_3-01 "
       "NRTHMK-03 PILLAR_2-04 TIN_1-04 TIN_2-05 TIN_4-03 WHITEBG2-03"),
    _c('sidra', 'JESSIE-TRAIN', 'Jessie, close-up on the train (the Midgar model)', 33, '4617698ef664',
       "ROOTMAP-01",),
    _c('bob', 'RENO', 'Reno', 21, 'cb29f7fb1ed0',
       "CHRIN_1A-02 CHRIN_1B-02 DATIAO_1-03 DATIAO_2-03 DATIAO_4-03 DATIAO_6-11 DATIAO_7-03 FSHIP_22-06 "
       "JUNPB_1-04 PILLAR_3-04 Q_2-01 SEMKIN_5-08 TUNNEL_6-09 UTAPB-12 UUTAI2-09"),
    _c('bob', 'RENO-B', 'Reno, second model (church, Gongaga)', 33, '03ef2f4738b4',
       "CHRIN_2-02 GONJUN2-09",
       note='its own 22-bone skeleton'),
    _c('cedric', 'RUDE', 'Rude', 33, 'f230a3a32a1d',
       "BLIN70_1-06 BLACKBG2-10 BLACKBG3-05 BLIN70_2-09 DATIAO_1-04 DATIAO_3-03 DATIAO_5-03 DATIAO_6-12 "
       "DATIAO_8-03 ELEOUT-04 FSHIP_22-05 GONJUN2-10 JUNONR1-12 JUNPB_3-09 PSDUN_1-07 Q_2-02 RCKTBAS2-03 "
       "TUNNEL_6-10 UTAPB-11 UUTAI2-10"),
    _c('mulva', 'ELENA', 'Elena', 25, '5d95bffba7d9',
       "PSDUN_1-08 DATIAO_6-10 GONJUN2-11 JUNPB_1-06 KURO_8-10 SNOW-03 TUNNEL_6-08 UTAPB-10 UTTMPIN4-07"),
    _c('puddy', 'TSENG', 'Tseng', 28, '494f24209fe7',
       "BLIN70_1-07 CHORACE2-10 EALIN_1-08 EALIN_12-08 ELEOUT-05 GNMK-04 JTMPIN1-09 JUNPB_1-05 KURO_8-09 "
       "PILLAR_3-06 PSDUN_1-06"),
    _c('mrs-ross', 'ELMYRA', 'Elmyra', 14, 'e87699ffba14',
       "EALIN_1-05 EALIN_12-05 MDS7ST3-10 MDS7ST32-06"),
    _c('maestro', 'CORNEO', 'Don Corneo', 22, 'd2f76f000d27',
       "COLNE_5-04 COLNE_6-04 DATIAO_6-08 UTTMPIN3-09 UTTMPIN4-04"),
    _c('president-vandelay', 'PRESIDENT-SHINRA', 'President Shinra', 10, '7e5cd6eb5017',
       "BLIN70_1-05 7MIN1-07 BLACKBG1-06 BLIN66_1-01 BLIN66_2-01 BLIN66_5-03 BLIN70_2-06 SOUTHMK2-03"),
    _c('mr-pitt', 'RUFUS', 'Rufus', 11, '201d05af368f',
       "BLIN70_3-05 BLIN66_6-01 BLIN70_4-01 DEL12-00 FSHIP_22-01 JUNBIN21-04 JUNBIN22-04 JUNBIN3-04 "
       "JUNDOC1A-05 JUNONR2-04 JUNONR4-01 RCKT-03 RCKT32-11 SHIP_2-03 TRNAD_51-08 TRNAD_52-08 TRNAD_53-08",
       chapter=5),
    _c('bookman', 'HEIDEGGER', 'Heidegger', 27, '978253634e33',
       "BLIN66_1-03 BLIN66_2-03 BLIN66_5-05 BLIN66_6-03 BLIN70_1-09 BLIN70_2-08 BLIN70_4-02 DEL12-01 "
       "FSHIP_22-02 JUNBIN21-08 JUNBIN22-05 JUNBIN3-05 JUNDOC1A-06 JUNONR2-05 JUNONR4-02 MD8BRDG2-08 "
       "SHIP_2-04"),
    _c('sue-ellen', 'SCARLET', 'Scarlet', 24, '417de40d792c',
       "BLIN66_1-05 BLIN66_2-05 BLIN66_5-06 BLIN66_6-02 BLIN70_4-03 CORELIN-04 FSHIP_22-03 GNMK-03 "
       "JUNBIN4-05 JUNBIN5-04 JUNONE5-03 JUNONE7-03 MD8BRDG2-09 MTCRL_3-10 TRNAD_51-09 TRNAD_52-09 "
       "TRNAD_53-09"),
    _c('lippman', 'REEVE', 'Reeve', 26, '5e43a1c74a1f',
       "BLIN66_1-06 BLACKBG7-11 BLIN66_2-06 BLIN66_5-07 BLIN66_6-04 BLIN70_1-08 BLIN70_2-07 BLIN70_4-04"),
    _c('kruger', 'PALMER', 'Palmer', 22, '881dfc1f1fb3',
       "BLIN66_1-02 BLIN66_2-02 BLIN66_5-04 BLIN66_6-05 BLIN70_2-05 BLIN70_3-07 ONNA_1-07 RCKT32-09 "
       "RKTSID-10",
       chapter=5),
    _c('whatley', 'HOJO', 'Hojo', 26, '1288be98e824',
       "BLIN66_1-04 BLIN66_2-04 BLIN67_1-03 BLIN67_3-04 BLIN68_1-05 BLIN68_2-05 CANON_2-08 DEL3-07 "
       "FSHIP_22-04 TRNAD_51-10 TRNAD_52-10 TRNAD_53-10",
       priority='P2', chapter=5),
    _c('whatley', 'HOJO-YOUNG', "Hojo, thirty years younger (Vincent's past)", 26, '011f72c88303',
       "SNMAYOR-06 NIVGATE3-02 NIVL_4-02 SININB33-02",
       chapter=10),
    _c('davola', 'ZANGAN', 'Zangan', 13, 'a3ff99459e6d',
       "NIVL-08 BLACKBG5-09 NIVINN_1-11 NIVL_3-10 NIVL_B1-03 NIVL_B12-03 NIVL_B2-03"),
    _c('lloyd', 'DYNE', 'Dyne', 31, 'e9f9ff62bb91',
       "DYNE-07 BLACKBG6-08"),
    _c('lloyd', 'DYNE-YOUNG', "Dyne before Corel burned (Barret's flashback)", 31, '6149814785bf',
       "COREL1-01 CORELIN-01 MTCRL_3-04"),
    _c('poppie', 'BUGENHAGEN', 'Bugenhagen', 33, '2f15f3787e27',
       "BUGIN1A-08 BUGIN1B-08 BUGIN1C-09 BUGIN2-08 BUGIN3-01 COSIN2-09 COSIN5-03 COS_BTM-15 COS_BTM2-09 "
       "FSHIP_1-08 FSHIP_4-09 GIDUN_1-09 GIDUN_2-09 GIDUN_3-09 GIDUN_4-09 HEKIGA-09 LOSLAKE1-09 LOSLAKE3-03 "
       "SETO1-07 WHITE1-09 WHITE2-09",),
    _c('poppie', 'BUGENHAGEN-DYING', 'Bugenhagen lying down (his last scene)', 33, 'da5a5bee67f6',
       "BUGIN2-11",
       priority='P3', chapter=15),
    _c('estelle', 'SHERA', 'Shera', 25, 'b3df1f793583',
       "RCKTIN3-01 BLACKBG3-06 RCKT-05 RCKT3-08 RCKTIN6-09 RCKTIN7-08 RKTSID-09"),
    _c('kramers-father', 'GODO', 'Godo', 33, 'ac4522b50d38',
       "5TOWER-13 UTTMPIN2-04",),
    _c('jimmy', 'GORKY', 'Gorky', 19, '6fc96a316a8a',
       "5TOWER-09 UTMIN2-09 UUTAI2-11"),
    _c('ping', 'SHAKE', 'Shake', 16, 'ca45441f3801',
       "5TOWER-10 UTMIN2-10 UUTAI1-11"),
    _c('sid-fields', 'CHEKHOV', 'Chekhov', 17, '838792c2b682',
       "5TOWER-11 UTA_IM-04 UTTMPIN3-14 UUTAI1-09"),
    _c('mr-wilhelm', 'STANIV', 'Staniv', 13, '651ff49997dc',
       "5TOWER-12 UTAPB-08 UTAPB-09 UTA_WA-05 UTTMPIN3-13"),
    _c('babs', 'JENOVA', 'Jenova inside the planet (before Babs·SYNTHESIS)', 33, '6c7ea49fcd07',
       "LAS4_4-08",
       chapter=17),
    # FF7's chocobos: giant chickens (docs/AIR_BUD.md "The chickens", T564). Face 0x21: the eyes are geometry.
    _c('chicken', 'CHOCOBO', 'the bird (the farm and its stables, Kalm, Mideel, the Highwind, the Whisperer)', 33,
       '1e15629dfdf3',
       "FRCYO-05 ELMIN4_2-04 FARM-03 FARM-04 FARM-05 FARM-07 FRCYO-06 FRCYO-07 FRCYO-08 FRCYO-09 FRCYO-10 "
       "FRCYO-11 FSHIP_5-03 ITOWN1B-02 ITOWN_I-09 ITOWN_M-09 ITOWN_W-09 ZZ3-04",
       note='every stable, pen and riding bird in the field; the race birds and the world map\'s are not BSX models'),
    _c('chicken', 'CHOCOBO-FAT', 'the fat mascot suit (Gold Saucer)', 33, '6463907d2bf1',
       "GLDST-13 GAMES-12 GAMES-13 JET-12",
       priority='P3', chapter=7),
    _c('chicken', 'CHOCOBO-CARRIAGE', 'pulling the carriage (Wall Market, the Corel desert)', 33, '929a43253df9',
       "MDS6_2-02 DESERT1-03 JAIL3-04",
       priority='P3', chapter=4, note='one model with the wagon and its driver: only the bird changes'),
)

# Map models that share a cast member's face id but are not in COSTUMES (crowds, Ifalna, Lucrecia,
# Gast): editing that face's eyes or mouth in FIELD.TDB changes them too. Faces 0-8 are also the party's.
OTHER_FACE_USERS = {1: 2, 13: 283, 14: 121, 16: 23, 17: 369, 18: 66, 19: 81, 25: 5, 28: 3}
PARTY_FACES = range(9)               # face = character - 1 (Cloud 0 … Vincent 8)


def by_instance() -> dict[str, Costume]:
    return {i: c for c in COSTUMES for i in c.instances}


def of_subject(subject: str) -> list[Costume]:
    return [c for c in COSTUMES if c.subject == subject]


def face_note(c: Costume) -> str:
    """Who else shows this costume's eyes and mouth (FIELD.TDB images are per face id, not per model)."""
    if c.face >= NO_FACE:
        return "No face textures (face 0x21): the eyes and mouth are in the mesh."
    others = sorted({f"{x.label} ({x.subject})" for x in COSTUMES if x.face == c.face and x.subject != c.subject})
    n = OTHER_FACE_USERS.get(c.face, 0)
    who = others + ([f"{n} other map model{'s' if n > 1 else ''}"] if n else [])
    if c.face in PARTY_FACES:
        who.insert(0, "the party model (and its other costume models)")
    if not who:
        return f"Face {c.face} (FIELD.TDB eyes and mouth) is its own."
    return (f"Face {c.face}'s eyes and mouth (FIELD.TDB) are shared with {', '.join(who)}: edited there, "
            "they change on all of them.")


# -- the scan the table was made from (and is checked against) ---------------------------------

def signature(mf: ModelFile, m: Model) -> str:
    """sha1 of a model's part meshes as stored, without the blocks' alignment padding (12 hex digits)."""
    h = hashlib.sha1()
    for p in m.parts:
        h.update(_mesh_bytes(replace(mf.meshes[p.mesh], tail=b"")))
    return h.hexdigest()[:12]


def scan(disc) -> dict[tuple[int, str], list[str]]:
    """(face, signature) -> MAP-NN of every non-party model in every BSX on the disc (stubs skipped)."""
    from .. import lzss
    out: dict[tuple[int, str], list[str]] = {}
    for e in disc.iso.entries():
        if not (e.path.startswith("FIELD/") and e.path.endswith(".BSX")):
            continue
        try:
            mf = ModelFile.parse(lzss.decompress(disc.iso.read(e)))
        except ValueError:
            continue                         # the 1-sector stubs (WM*.BSX, TRAP, PASS…)
        if mf.kind != "bsx":
            continue
        name = e.path[6:-4]
        for i, m in enumerate(mf.models):
            if m.character == 0 and m.parts:
                out.setdefault((m.face, signature(mf, m)), []).append(f"{name}-{i:02d}")
    return {k: sorted(v) for k, v in out.items()}


def check(found: dict[tuple[int, str], list[str]]) -> list[str]:
    """Differences between COSTUMES and a scan: every costume holds exactly the instances of its
    (face, signature)s, no instance is in two costumes, and the other users of cast faces add up."""
    out = []
    seen: dict[str, str] = {}
    for c in COSTUMES:
        want = sorted({i for s in c.sigs for i in found.get((c.face, s), [])})
        if not want:
            out.append(f"{c.id}: no model with face {c.face} and signature {' '.join(c.sigs)}")
        elif sorted(c.instances) != want:
            extra, missing = sorted(set(c.instances) - set(want)), sorted(set(want) - set(c.instances))
            out.append(f"{c.id}: instances differ" + (f"; not on the disc: {' '.join(extra)}" if extra else "")
                       + (f"; missing: {' '.join(missing)}" if missing else ""))
        for i in c.instances:
            if i in seen:
                out.append(f"{i} is in {seen[i]} and {c.id}")
            seen[i] = c.id
    cast_keys = {(c.face, s) for c in COSTUMES for s in c.sigs}
    faces = {c.face for c in COSTUMES if c.face < NO_FACE}
    others = {f: sum(len(v) for (ff, s), v in found.items() if ff == f and (ff, s) not in cast_keys) for f in faces}
    others = {f: n for f, n in others.items() if n}
    if others != OTHER_FACE_USERS:
        out.append(f"OTHER_FACE_USERS is {OTHER_FACE_USERS}, the disc says {others}")
    return out


# -- art lint (fs7 check) ----------------------------------------------------------------------

def subject_title(subject: str) -> str:
    from ..review import PEOPLE
    for w in list(PEOPLE) + list(NPCS):
        if w.key == subject:
            return f"{w.name} ({w.ff7})"
    return subject


def _few(names: list[str], n: int = 6) -> str:
    return " ".join(names[:n]) + (f" … ({len(names) - n} more)" if len(names) > n else "")


def lint(replaced: set[str], party: dict[str, str] | None = None) -> list[str]:
    """Warnings for a named character replaced in some maps but not others. `replaced`: the
    MAP-NN (and party BCX) names mod/models/field has a glTF for; `party`: subject -> BCX name."""
    out = []
    for c in COSTUMES:
        done = [i for i in c.instances if i in replaced]
        if done and len(done) < len(c.instances):
            todo = [i for i in c.instances if i not in replaced]
            who = subject_title(c.subject)
            who += "" if who.endswith(f"({c.label})") else f", {c.label}"
            out.append(f"mod/models/field: {c.id} ({who}) replaced in {_few(done)} but "
                       f"not in {_few(todo)}: {len(todo)} of its {len(c.instances)} BSX copies still show FF7's; "
                       "put the glTF on every instance (fs7 review show " + c.id + ")")
    for s in dict.fromkeys(c.subject for c in COSTUMES):
        cs = of_subject(s)
        bcx = (party or {}).get(s)
        started = [c.key for c in cs if any(i in replaced for i in c.instances)] + ([bcx] if bcx in replaced else [])
        untouched = [c for c in cs if not any(i in replaced for i in c.instances)]
        if started and untouched:
            n = sum(len(c.instances) for c in untouched)
            out.append(f"mod/models/field: {subject_title(s)} has {', '.join(started)} replaced but "
                       + ", ".join(f"{c.key} ({len(c.instances)})" for c in untouched)
                       + f" still show FF7's ({n} map model{'s' if n > 1 else ''}; fs7 review list '{s}/field/*')")
    return out


def markdown() -> str:
    """docs/STUDIO.md's table."""
    rows = ["| Asset | Character: costume | Face | Mesh signature | Copies (maps) | Instances, representative first |",
            "| --- | --- | --- | --- | --- | --- |"]
    for c in COSTUMES:
        n, m = len(c.instances), len(c.maps)
        rows.append(f"| `{c.id}` | {subject_title(c.subject)}: {c.label} | {c.face} | {' '.join(c.sigs)} | "
                    f"{n}{f' ({m})' if m != n else ''} | {' '.join(c.instances)} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    import argparse
    from .. import config
    from ..disc import Disc
    ap = argparse.ArgumentParser(prog="python -m fs7.fieldmodel.cast", description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print every costume and its instances")
    ap.add_argument("--markdown", action="store_true", help="print docs/STUDIO.md's table")
    args = ap.parse_args(argv)
    if args.markdown:
        print(markdown())
        return 0
    if args.list:
        for c in COSTUMES:
            print(f"{c.id:40} face {c.face:2} {' '.join(c.sigs)} {len(c.instances):3} {' '.join(c.instances)}")
        return 0
    disc = Disc.open(config.base_bin(1))
    try:
        problems = check(scan(disc))
    finally:
        disc.close()
    for p in problems:
        print(p)
    n = sum(len(c.instances) for c in COSTUMES)
    print(f"{len(COSTUMES)} costumes, {n} map models: " + ("matches disc 1" if not problems else
                                                         f"{len(problems)} differences"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
