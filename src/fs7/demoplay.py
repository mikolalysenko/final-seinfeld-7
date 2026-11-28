"""Play Demo: Reactor end to end, headless (T294), and the walk that makes its save.

    uv run python -m fs7.demo play [CUE] [--out DIR] [--from STAGE] [--stop STAGE]

On the demo disc (`make demo`), from its card (`make demo-save`, fs7.demo), like a player:
Continue, FILE 01, the reactor's door (Biggs's and Jessie's doors, the lift,
the pipes and ladders), the bomb scene and the Guard Scorpion fought with the
demo's Cameos and a Snap!, the timed escape back up, the explosion, Sector 8
and the Thanks-for-playing card, then the game-over screen back to the title.
`make demo-save` uses the same Run for the way there from New Game (stages
boot, station, first-fight, to-reactor: the real opening, the first fight,
the naming screens, the gate). Walking goes over the walkmesh
(fs7.emu.walk), scenes are pressed through like `until_free`, battles are
attached as the field starts them (fs7.scenario._until_battle). Random
battles are turned off map by map from the lift on (walk.no_encounters), so
the escape is timed by the story, not luck.

Writes to DIR (default `<disc folder>/shots/demo/`): a still per moment
(`NN-name.png`), `demo-run-sheet.png` (the stills, at most 1600 px wide: the
studio's ui/demo card), `demo-run.mp4` (the highlights at 30 fps), `run.json`
(each stage: frames, map, moment, party, what happened) and
`states/<stage>.state` to start again from a stage with --from. With
--dialogs also a still of every dialog page once it is typed (`dialog/`,
`demo-text-N-sheet.png`, 16 to a sheet) and `dialog.json`: each page's text, map
and string index, and the enemies' battle lines as text, in order, to read the
mission's text without playing it (T304).
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import time
from pathlib import Path

from . import config
from .emu import field, menu, savemap, walk
from .emu import ram as R

STAGES = ["continue", "reactor", "lift", "pipes", "core", "scorpion", "escape", "lift-up", "way-out", "ending"]
TO_SAVE = ["boot", "station", "first-fight", "to-reactor"]       # make_save's way there from New Game
SUMMONS = {"The Wiz": 3, "Soup Nazi": 2, "Face Painter": 1, "Junior Mint": 10}


class RunError(RuntimeError):
    pass


class Run:
    def __init__(self, m, out: Path, *, on_battle=None):
        self.on_battle = on_battle
        self.m = m
        self.out = out
        self.stills: list[tuple[str, Path]] = []
        self.log: list[dict] = []
        self.events: list = []
        self._ff = None
        self._size = None
        self.rec = False
        self._movie: list | None = None        # [start frame, recording before, shot taken]
        self.movies = 0
        self.texts: Path | None = None         # --dialogs: every dialog page and battle line, for review
        self.said: list[dict] = []
        self._open: dict[int, str] = {}        # window id -> the page last captured in it
        self._typed: dict[int, tuple[str, int]] = {}   # window id -> (page, frame it was all typed)
        self._pool = b""

    # -- pictures --------------------------------------------------------------------------
    def shot(self, name: str) -> Path:
        p = self.out / f"{len(self.stills) + 1:02d}-{name}.png"
        self.m.shot(p)
        self.stills.append((name, p))
        return p

    # -- the text, for review (--dialogs) --------------------------------------------------
    def _said(self, kind: str, text: str, frame, **kw) -> None:
        from PIL import Image
        p = self.texts / f"{len(self.said) + 1:03d}-{kind}.png"
        Image.fromarray(frame).save(p)
        self.said.append({"kind": kind, "text": text, "file": str(p), "frame": self.m.frames,
                          "moment": self.m.u16(R.GAME_MOMENT), **kw})

    def capture_windows(self) -> None:
        """Each dialog page once, when it is fully typed (and each choice)."""
        if self.texts is None or self.m.frame is None:
            return
        ws = field.windows(self.m)
        for k in set(self._open) - {w.id for w in ws}:
            del self._open[k]
        for k in set(self._typed) - {w.id for w in ws}:
            del self._typed[k]
        for w in ws:
            if w.state not in field.FINISHED or not w.text.strip() or self._open.get(w.id) == w.text:
                continue
            seen = self._typed.get(w.id)
            if seen is None or seen[0] != w.text:      # the last letters reach the screen a few frames later
                self._typed[w.id] = (w.text, self.m.frames)
                continue
            if self.m.frames - seen[1] < 6:
                continue
            self._open[w.id] = w.text
            try:
                where = self.map_name()
            except Exception:
                where = str(self.m.field_id())
            self._said("field", w.text, self.m.frame, map=where, index=w.index)

    def _watch_battle_text(self, m) -> None:
        """Enemy AI lines (the battle message box), as text: when each is drawn can't be
        told from RAM (the attack's name shows in the same box first)."""
        from .emu import battle as B
        raw = m.read(B.MESSAGE, B.MESSAGE_POOL)
        hp, max_hp = struct.unpack("<II", m.read(B.actor_addr(0) + B.A_HP, 8))
        if R.field_loaded(m) or m.u16(B.BATTLE_ID) >= 1024 or not 0 < max_hp <= B.MAX_HP or hp > max_hp:
            self._pool = raw                # not in a battle (field, title, loads): what the pool holds is old
            return
        if raw == self._pool:
            return
        old = self._pool.split(b"\xff")[:-1]
        self._pool = raw
        from . import text
        for i, entry in enumerate(raw.split(b"\xff")[:-1]):
            if not entry or not entry[0] or entry[0] >= 0xE0 and entry[0] != 0xEA or entry in B.ENGINE_LINES:
                continue
            if i >= len(old) or old[i] != entry:
                self.said.append({"kind": "battle", "text": text.decode(entry + b"\xff", stop_at_end=True).strip(),
                                  "frame": m.frames, "battle": m.u16(B.BATTLE_ID)})

    def _frame(self, m) -> None:
        if self.texts is not None:
            self._watch_battle_text(m)
            if m.frames % 4 == 0 and R.field_loaded(m):     # windows pressed through outside progress (wait_end)
                self.capture_windows()
        self._watch_movie(m)
        if not self.rec or m.frames % 2 or m.frame is None:
            return
        from PIL import Image
        img = Image.fromarray(m.frame).convert("RGB")
        if self._size is None:
            self._size = (640, 480)
            self._ff = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{self._size[0]}x{self._size[1]}", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p",
                 "-c:v", "libx264", "-crf", "23", str(self.out / "demo-run.mp4")], stdin=subprocess.PIPE)
        if img.size != self._size:
            img = img.resize(self._size)
        self._ff.stdin.write(img.tobytes())

    def _watch_movie(self, m) -> None:
        """Field movies (the reactor blowing up, MK8): in the video, and a still of the liveliest frame."""
        playing = m.u8(R.REQUEST) in (3, 4)
        if playing and self._movie is None:
            self._movie = [m.frames, self.rec, []]
            self.rec = True
        elif self._movie is not None:
            start, before, frames = self._movie
            if playing and (m.frames - start) % 15 == 0 and m.frame is not None:
                frames.append(m.frame.copy())
            elif not playing:
                self.rec = before
                self._movie = None
                if frames:
                    self.movies += 1
                    self.still(f"movie-{self.movies}", liveliest(frames, menu=False))

    def still(self, name: str, frame) -> Path:
        """A still from a frame grabbed earlier (a Cameo mid-cast)."""
        from PIL import Image
        p = self.out / f"{len(self.stills) + 1:02d}-{name}.png"
        Image.fromarray(frame).save(p)
        self.stills.append((name, p))
        return p

    def record(self, on: bool) -> None:
        self.rec = on

    def close(self) -> None:
        if self._ff:
            self._ff.stdin.close()
            self._ff.wait()

    # -- state -------------------------------------------------------------------------------
    def info(self) -> dict:
        try:
            l = walk.leader(self.m)
            lead = [round(l.x), round(l.y), l.triangle]
        except walk.WalkError:
            lead = None
        return {**R.snapshot(self.m), "leader": lead, "party": savemap.party(self.m)}

    def note(self, event: str, **kw) -> None:
        self.events.append({"frame": self.m.frames, "event": event, **kw})

    # -- moving on ---------------------------------------------------------------------------
    def progress(self, cond, limit: int = 20000, battle=None) -> int:
        """Run the story on until cond(): Circle through windows, keep the
        offered names, wait out movies and loads, fight the battles the field
        starts with the supplied handler or the run's default handler. Without
        a handler, play the battle using the confirm button. Returns frames."""
        m = self.m
        start, idle = m.frames, 0
        while True:
            self.capture_windows()
            if cond():
                break
            if m.frames - start > limit:
                raise RunError(f"not there in {limit} frames ({self.info()}, "
                               f"{[w.lines for w in field.windows(m)]})")
            req = m.u8(R.REQUEST)
            if req == field.NAMING:
                field.accept_name(m)
                self.note("name kept")
                continue
            if req == 2:
                from .scenario import _until_battle
                b, _ = _until_battle(m, 4000)
                self.note("battle")
                handler = self.on_battle if battle is None else battle
                if handler is not None:
                    handler(b)
                if b.wait_end() == "lose":
                    raise RunError("the party lost the battle")
                idle = 0
                continue
            ws = field.windows(m)
            if any(w.state == 6 and w.cursor is not None for w in ws):
                self.note("choice", lines=[w.lines for w in ws])
                m.run(field.HAND_SETTLE)
                m.tap("circle", 4, 20)
                continue
            if any(w.state in field.WAITING for w in ws):
                m.run(field.HAND_SETTLE)
                self.capture_windows()
                m.tap("circle", 4, 10)
                idle = 0
                continue
            idle += 1
            if idle % 8 == 0 and req == 0 and not walk.free(m):   # a line whose window waits for a button
                m.tap("circle", 4, 10)
                continue
            m.run(10)
        return m.frames - start

    def free(self, limit: int = 20000) -> None:
        self.progress(lambda: walk.free(self.m), limit)

    def map_name(self) -> str:
        return self._fields()[self.m.field_id()]["name"]

    def _fields(self) -> dict:
        if not hasattr(self, "_table"):
            from . import scenes
            from .disc import Disc
            d = Disc.open(self.m.image.with_suffix(".bin"))
            try:
                self._table = scenes.field_table(d.iso)
                self._dats = {}
                self._disc_path = self.m.image.with_suffix(".bin")
            finally:
                d.close()
        return self._table

    def gateway(self, dest: str):
        from . import scenes
        from .disc import Disc
        from .field import FieldDat
        t = self._fields()
        name = t[self.m.field_id()]["name"]
        d = Disc.open(self.m.image.with_suffix(".bin"))
        try:
            f = FieldDat.from_file(d.read(f"FIELD/{name}.DAT"))
        finally:
            d.close()
        for g in scenes.gateways(f):
            if t.get(g.field_id, {}).get("name") == dest:
                return g
        raise RunError(f"{name} has no gateway to {dest}")

    def gate(self, dest: str) -> dict:
        """Walk onto the gateway to `dest` and on across its line."""
        m = self.m
        g = self.gateway(dest)
        (x1, y1, z1), (x2, y2, z2) = g.line
        here = walk.leader(m)
        mx, my, triangle = walk.line_target(walk.Mesh.read(m), g.line, here)
        res = walk.walk_to(m, mx, my, triangle=triangle, limit=3000)
        if res.get("stopped"):
            return res
        fid = m.field_id()
        nx, ny = -(y2 - y1), (x2 - x1)
        if nx * (mx - here.x) + ny * (my - here.y) < 0:
            nx, ny = -nx, -ny
        # At angled doorways the nearest pad direction can push straight into a wall.
        # Keep pushing while the leader moves. If stationary, try either adjacent heading.
        directions = iter(((nx, ny), (nx - ny, ny + nx), (nx + ny, ny - nx)))
        pad = walk.pad_for(m, *next(directions))
        last = walk.position(m)
        for frame in range(1, 241):
            m.run(1, pad)
            if m.u8(R.REQUEST) or m.field_id() != fid:
                break
            if frame % 12 == 0:
                stopped = walk.interrupted(m)
                if stopped:
                    return {**res, "stopped": stopped}
                pos = walk.position(m)
                if pos == last:
                    heading = next(directions, None)
                    if heading is None:
                        break
                    pad = walk.pad_for(m, *heading)
                last = pos
        return res

    def travel(self, dest: str, tries: int = 6, calm: bool = False) -> None:
        """Through the gateway to map `dest`, fighting what comes on the way."""
        m = self.m
        here = m.field_id()
        self.free()
        for _ in range(tries):
            res = self.gate(dest)
            self.note("gate", to=dest, stopped=res.get("stopped"))
            self.progress(lambda: walk.free(m) or m.field_id() != here, limit=12000)
            if m.field_id() != here:
                break
        else:
            raise RunError(f"didn't get to {dest} ({self.info()})")
        self.arrive(calm)

    def arrive(self, calm: bool = False) -> None:
        m = self.m
        m.wait_field()
        m.field_loop()
        if calm:
            walk.no_encounters(m)
        self.free()
        self.note("map", map=self.map_name())

    def cross(self, name: str, push: int = 90) -> None:
        """Onto LINE entity `name` (a hop, a lift door): walk there, push on
        toward its middle, Circle if its script waits for it."""
        m = self.m
        e = walk.entity(m, name)
        x1, y1, _, x2, y2, _ = e.line
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        res = walk.walk_to(m, to=name, margin=10)
        acted = bool(res.get("stopped"))
        if not acted:
            for _ in range(push):
                l = walk.leader(m)
                m.run(1, walk.pad_for(m, mx - l.x, my - l.y))
                if walk.interrupted(m):
                    acted = True
                    break
        if not acted:                  # a line whose script waits for Circle (a hop, a ladder)
            for _ in range(3):
                m.tap("circle", 4, 16)
                if walk.interrupted(m) or m.u8(R.REQUEST):
                    break
        m.run(30)
        self.climb()
        self.free(4000)
        self.note("line", name=name, at=self.info()["leader"])

    def climb(self, way: str = "down", limit: int = 60) -> None:
        """On a ladder the leader only moves while the pad holds the way: hold
        `way` (then the other) until the player walks again."""
        m = self.m
        for _ in range(300):           # a hop or a climb onto the ladder plays out first
            try:
                if walk.leader(m).running in (0, None):
                    break
            except walk.WalkError:
                break
            m.run(2)
        if walk.free(m) or field.windows(m) or m.u8(R.REQUEST):
            return
        for d in (way, "up" if way == "down" else "down"):
            for _ in range(limit):
                m.run(20, d)
                if walk.free(m) or field.windows(m) or m.u8(R.REQUEST):
                    return

    def ladder(self, name: str, way: str) -> None:
        m = self.m
        walk.walk_to(m, to=name, margin=10)
        for _ in range(4):
            m.tap("circle", 4, 16)
            if not walk.free(m):
                break
        self.climb(way)
        self.free(4000)
        self.note("ladder", name=name, way=way, at=self.info()["leader"])

    def talk(self, who: str, tries: int = 3) -> None:
        """Talk to `who`; a scene that takes over on the way (a line the walk
        crossed) is played out first, then the walk tries again."""
        for i in range(tries):
            try:
                walk.talk(self.m, who)
                break
            except walk.WalkError as e:
                if "took over" not in str(e) or i == tries - 1:
                    raise
                self.note("scene on the way", who=who)
                self.free()
        self.free()
        self.note("talk", who=who, moment=self.m.u16(R.GAME_MOMENT))

    def reachable(self, name: str) -> bool:
        e = walk.entity(self.m, name)
        x1, y1, _, x2, y2, _ = e.line
        try:
            walk.walk_to(self.m, (x1 + x2) / 2, (y1 + y2) / 2, limit=1)
            return True
        except walk.WalkError as ex:
            return "another part" not in str(ex)

    # -- battles -------------------------------------------------------------------------------
    def fight(self, b, plan: list[tuple[int, str]], shots: dict[str, str], hp_kill: int = 20) -> None:
        """Play a battle: `plan` = (party slot, "Cameo name" | "snap" | "attack") in
        turn order where possible; then attacks (or a Snap! when the gauge is full)
        until the enemies fall; after `hp_kill` actions the rest is killed."""
        m = self.m
        todo = list(plan)
        done = 0
        while b.in_battle() and any(not a.dead for k, a in b.enemies().items()):
            try:
                slot = b.wait_turn(None, limit=4000)
            except Exception as e:      # the battle ended while waiting
                self.note("battle ended", why=str(e)[:80])
                break
            want = next((p for p in todo if p[0] == slot), None)
            if want:
                todo.remove(want)
            what = want[1] if want else ("snap" if savemap.read_cache(m, slot)["limit_gauge"] >= 255 else "attack")
            try:
                if what in SUMMONS:
                    self.record(True)
                    frames: list = []

                    def grab(mm, frames=frames):
                        if mm.frames % 10 == 0 and mm.frame is not None:
                            frames.append(mm.frame.copy())
                    e = b.summon(SUMMONS[what], who=slot, shots=grab)
                    if what in shots and frames:
                        self.still(shots[what], liveliest(frames))
                elif what == "snap":
                    self.record(True)
                    e = b.limit(0, who=slot)
                else:
                    e = b.attack(who=slot)
                self.note("action", who=slot, what=what, action=e.get("action"),
                          enemy_hp={k: a.get("hp") for k, a in (e.get("after") or {}).items() if int(k) >= 4})
            except Exception as ex:
                self.note("action failed", who=slot, what=what, why=str(ex)[:120])
                if b.in_battle():
                    m.tap("cross", 4, 20)
            done += 1
            if done >= hp_kill:
                self.note("rest killed")
                b.kill()
                break
        b.wait_end()

    # -- the run ---------------------------------------------------------------------------------
    def stage(self, name: str) -> None:
        getattr(self, "s_" + name.replace("-", "_"))()

    def s_boot(self) -> None:
        from .emu.boot import TITLE_FRAMES
        m = self.m
        m.run(TITLE_FRAMES)
        m.new_game()
        m.run_until(lambda: m.u8(R.REQUEST) in (3, 4), 2000, what="the intro")

    def s_continue(self) -> None:
        from .demo import card_for, continue_from_card
        m = self.m
        self.record(True)
        continue_from_card(m, card_for(m.image).read_bytes())
        self.free()
        m.run(30)
        self.shot("continue-at-the-reactor")
        menu.open(m)
        m.run(40)
        self.shot("menu-party-of-three")
        menu.close(m)
        self.record(False)
        if savemap.party(m) != [0, 1, 2]:
            raise RunError(f"the card loads with the party {savemap.party(m)}")

    def s_station(self) -> None:
        m = self.m
        self.free(16000)
        self.record(True)
        m.run(30)
        self.shot("station")
        self.record(False)

    def s_first_fight(self) -> None:
        """The station guards (battle 300): FF7's own party here, Jerry alone, won at once."""
        m = self.m
        res = walk.walk_to(m, triangle=9, limit=2000)
        if res.get("stopped") != "battle":
            self.progress(lambda: m.u8(R.REQUEST) == 2, 3000, battle=lambda b: None)
        self.free()

    def s_to_reactor(self) -> None:
        m = self.m
        self.travel("MD1_1")
        walk.walk_to(m, triangle=62, limit=3000)              # Biggs asks the name; MKUP; the gate
        self.progress(lambda: m.field_id() == 118 and walk.free(m))
        self.travel("NRTHMK")                                  # the save is made here (fs7.demo)

    def s_reactor(self) -> None:
        m = self.m
        self.travel("NMKIN_1")
        self.talk("av_b")                                      # on the way, the door scene: Barret joins
        if m.u16(R.GAME_MOMENT) < 11 or savemap.party(m) != [0, 1, 2]:
            raise RunError(f"after NMKIN_1's door scene: moment {m.u16(R.GAME_MOMENT)}, party {savemap.party(m)}")                                      # Biggs's door
        try:
            self.travel("ELEVTR1", tries=1)
            return
        except (RunError, walk.WalkError):
            pass
        self.talk("av_j")                                      # Jessie's door
        try:
            self.travel("ELEVTR1", tries=1)
            return
        except (RunError, walk.WalkError):
            pass
        walk.walk_to(m, -1680, 4420, margin=10)                # the lift door's line: Circle on it
        for _ in range(5):
            m.tap("circle", 4, 30)
        self.travel("ELEVTR1")

    def lift(self, back: str) -> None:
        m = self.m
        walk.walk_to(m, triangle=8, margin=10, stop=False)     # the lift's buttons
        m.tap("circle", 4, 30)
        self.progress(lambda: not walk.free(m), 600)
        self.free(8000)
        walk.walk_to(m, to="jp0", margin=10)
        self.progress(lambda: m.field_id() != 121, 4000)
        self.arrive(calm=back == "up")

    def s_lift(self) -> None:
        self.lift("down")
        self.travel("NMKIN_3", calm=True)

    def s_pipes(self) -> None:
        m = self.m
        self.cross("jp0")
        if walk.entity(m, "av_j").talkable and m.u16(R.GAME_MOMENT) < 14:
            self.talk("av_j")
        self.cross("jp2")
        for name in ("ladd1", "ladu1", "lad0"):
            if self.reachable(name) and name == "ladd1":
                self.ladder(name, "down")
        self.travel("NMKIN_4", calm=True)
        self.ladder("ladd1", "down")
        self.travel("NMKIN_5", calm=True)

    def s_core(self) -> None:
        m = self.m
        self.talk("mtr")                                       # the Restore materia
        walk.walk_to(m, triangle=7, margin=10)                 # onto the core: Barret's bomb scene
        if self.texts is not None:                             # its lines, up to the battle request
            self.progress(lambda: m.u8(R.REQUEST) == 2 or not R.field_loaded(m), 8000)
        from .scenario import _until_battle
        b, _ = _until_battle(m, 8000)
        self._scorpion = b

    def s_scorpion(self) -> None:
        m = self.m
        b = getattr(self, "_scorpion", None)
        if b is None:
            from .scenario import _until_battle
            b, _ = _until_battle(m, 600)
        self.record(True)
        m.run(90)
        self.shot("guard-scorpion")
        self.fight(b, [(0, "The Wiz"), (2, "Face Painter"), (1, "Soup Nazi"), (0, "snap")],
                   {"The Wiz": "scorpion-the-wiz", "Face Painter": "scorpion-face-painter",
                    "Soup Nazi": "scorpion-soup-nazi"}, hp_kill=14)
        self.free(6000)
        m.run(30)
        self.shot("ten-minutes")
        self.record(False)
        if savemap.party(m) != [0, 1, 2] or m.u16(R.GAME_MOMENT) != 27:
            raise RunError(f"after the Scorpion: {self.info()}")

    def s_escape(self) -> None:
        walk.no_encounters(self.m)
        self.travel("NMKIN_4", calm=True)
        self.ladder("ladd1", "up")
        self.travel("NMKIN_3", calm=True)
        self.ladder("ladu1", "up")
        self.free_jessie()
        self.ladder("lad0", "up")
        self.cross("jp1")
        self.travel("NMKIN_2", calm=True)
        self.travel("ELEVTR1", calm=True)

    def free_jessie(self) -> None:
        """NMKIN_3 on the way out: Jessie's leg is caught at the end of a girder.
        The item on the girder (po0, a Muffin Top) stands in the way until it is
        picked up, then talk to her: she runs ahead to open NMKIN_1's door."""
        m = self.m
        e = walk.entity(m, "av_j")
        if not (e.talkable and e.visible):
            self.note("Jessie isn't caught here")
            return
        item = walk.entity(m, "po0")
        if item.talkable and item.visible:
            self.talk("po0")
        self.talk("av_j")

    def s_lift_up(self) -> None:
        self.lift("up")

    def s_way_out(self) -> None:
        m = self.m
        for who in (None, "av_j", "av_b", "av_j", "av_b"):
            if who:
                try:
                    self.talk(who)
                except walk.WalkError as e:
                    self.note("talk refused", who=who, why=str(e)[:80])
            try:
                self.gate("NRTHMK")
                self.progress(lambda: walk.free(m) or m.field_id() != 120, limit=12000)
                if m.field_id() != 120:
                    return
            except (RunError, walk.WalkError) as e:
                self.note("way out blocked", why=str(e)[:120])
        raise RunError(f"no way out of NMKIN_1 ({self.info()})")

    def s_ending(self) -> None:
        m = self.m
        self.record(True)
        self.progress(lambda: any("Thanks for playing" in w.text and w.state in field.FINISHED
                                  for w in field.windows(m)), 20000)
        m.run(20)
        self.shot("end-card")
        m.tap("circle", 4, 30)
        m.run_until(lambda: any(w.state in field.FINISHED for w in field.windows(m)), 300, what="the last page")
        m.run(20)
        self.capture_windows()
        self.shot("end-card-2")
        m.tap("circle", 4, 10)
        m.run(600)
        self.shot("game-over")
        self.note("game over", module=m.u8(R.MODULE), field=m.u16(R.FIELD_ID), sig=m.read(R.FIELD_SCRIPT, 4).hex())
        from .demo import at_title
        start, pressed = m.frames, 0
        while not at_title(m):              # the game-over screen: on its own or with a button, the title
            if m.frames - start > 9000:
                raise RunError(f"the title never came back ({self.info()})")
            m.run(30)
            if m.frames - start > 600 * (pressed + 1) and pressed < 3:
                m.tap("circle", 6, 30)
                pressed += 1
        self.note("title after", frames=m.frames - start, pressed=pressed)
        m.run(900)
        self.shot("title-again")
        self.record(False)
        self.note("title", module=m.u8(R.MODULE), field=m.u16(R.FIELD_ID))


def liveliest(frames: list, menu: bool = True):
    """The frame of a Cameo or a movie most worth a still: of the middle 70%,
    the one with the most going on (the spread of its pixels) above the
    battle menu, so the creature and not an empty arena or a white flash."""
    import numpy as np
    n = len(frames)
    pool = frames[n * 15 // 100: max(n * 85 // 100, n * 15 // 100 + 1)]

    def score(f):
        a = np.asarray(f, dtype=np.float32)
        a = a[: a.shape[0] * 2 // 3] if menu else a
        return float(a.std()) - 0.3 * abs(float(a.mean()) - 110)
    return max(pool, key=score)


def sheet(stills: list[tuple[str, Path]], path: Path, width: int = 1600, cols: int = 4) -> Path:
    """The stills in a grid at most `width` px wide, each captioned."""
    from PIL import Image, ImageDraw
    w = width // cols
    h = w * 3 // 4
    rows = -(-len(stills) // cols)
    img = Image.new("RGB", (w * cols, (h + 18) * rows), (16, 16, 16))
    d = ImageDraw.Draw(img)
    for i, (name, p) in enumerate(stills):
        x, y = (i % cols) * w, (i // cols) * (h + 18)
        img.paste(Image.open(p).convert("RGB").resize((w, h)), (x, y))
        d.text((x + 4, y + h + 3), f"{i + 1}. {name}", fill=(230, 230, 230))
    img.save(path)
    return path


def text_sheets(said: list[dict], out: Path, key: str = "demo-text", per: int = 16, cols: int = 4) -> list[Path]:
    """--dialogs: the captured pages in order, `per` to a contact sheet at most
    1600 px wide (`<key>-N-sheet.png`), each captioned with where it was said."""
    pages = []
    said = [s for s in said if s.get("file")]          # battle lines are text only
    for n in range(0, len(said), per):
        chunk = said[n:n + per]
        stills = [(f"{s['map'] if s['kind'] == 'field' else 'battle ' + str(s.get('battle'))}"
                   + (f" ## {s['index']}" if s.get("index") is not None else ""), Path(s["file"])) for s in chunk]
        p = sheet(stills, out / f"{key}-{n // per + 1}-sheet.png", cols=cols)
        pages.append(p)
    return pages


def main(argv: list[str] | None = None) -> int:
    from .emu.boot import Machine
    from .tasks import channel
    p = argparse.ArgumentParser(prog="python -m fs7.demo play", description=__doc__.split("\n\n")[0])
    p.add_argument("image", nargs="?", help="the demo disc's .cue (default: out/demo/ on main, out/<branch>/demo/)")
    p.add_argument("--out", help="default: out/<branch>/shots/demo/")
    p.add_argument("--from", dest="start", choices=STAGES, default="continue", help="start from a saved stage")
    p.add_argument("--stop", choices=STAGES, help="stop after this stage")
    p.add_argument("--dialogs", action="store_true",
                   help="also a still of every dialog page (DIR/dialog/, demo-text-N-sheet.png) and dialog.json with the text and battle lines")
    a = p.parse_args(argv)
    from .demo import DEMO_IMAGE, disc_dir
    image = Path(a.image) if a.image else (disc_dir(channel()) / DEMO_IMAGE).with_suffix(".cue")
    out = Path(a.out) if a.out else image.parent / "shots" / "demo"     # the studio's ui/demo card finds it
    (out / "states").mkdir(parents=True, exist_ok=True)
    m = Machine(image)
    run = Run(m, out, on_battle=lambda b: b.kill())
    if a.dialogs:
        run.texts = out / "dialog"
        run.texts.mkdir(exist_ok=True)
    m.hooks.append(run._frame)
    first = STAGES.index(a.start)
    if first:
        m.load_state((out / "states" / f"{STAGES[first - 1]}.state").read_bytes())
        prev = out / "run.json"
        if prev.exists():
            old = json.loads(prev.read_text())
            run.stills = [(s["name"], Path(s["file"])) for s in old.get("stills", []) if Path(s["file"]).exists()
                          and s.get("stage") in STAGES[:first]]
            run.log = [s for s in old.get("stages", []) if s["stage"] in STAGES[:first]]
    ok = True
    try:
        for name in STAGES[first:]:
            t0, f0 = time.time(), m.frames
            n0 = len(run.stills)
            try:
                run.stage(name)
            except Exception as e:
                ok = False
                run.log.append({"stage": name, "error": f"{type(e).__name__}: {e}", **run.info(),
                                "events": run.events})
                try:
                    run.shot(f"{name}-error")
                except Exception:
                    pass
                print(f"{name}: FAILED {e}")
                break
            (out / "states" / f"{name}.state").write_bytes(m.save_state())
            run.log.append({"stage": name, "frames": m.frames - f0, "seconds": round(time.time() - t0, 1),
                            **run.info(), "events": run.events, "stills": [s[0] for s in run.stills[n0:]]})
            print(f"{name}: ok in {m.frames - f0} frames ({run.info()['field']}, moment {run.info()['moment']})")
            run.events = []
            if name == a.stop:
                break
    finally:
        run.close()
        m.close()
    stage_of = {}
    for s in run.log:
        for n in s.get("stills", []):
            stage_of[n] = s["stage"]
    if run.stills:
        sheet(run.stills, out / "demo-run-sheet.png")
    if run.texts is not None:
        (out / "dialog.json").write_text(json.dumps(run.said, indent=1, ensure_ascii=False))
        text_sheets(run.said, out)
    (out / "run.json").write_text(json.dumps({
        "image": str(image), "ok": ok, "stages": run.log,
        "stills": [{"name": n, "file": str(p), "stage": stage_of.get(n)} for n, p in run.stills]}, indent=1))
    print(f"{'done' if ok else 'stopped'}: {out}")
    return 0 if ok else 1
