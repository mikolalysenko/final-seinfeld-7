"""Exercise release saves in disposable persistent browser profiles against a private sync server.

    uv run --with playwright==1.64.1 python -m fs7.play.player.savecheck --browser chromium
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ... import config
from ...emu import ram as R
from ...tasks import channel
from .check import CHROMIUM_ARGS, Report, serve
from .walk import MENU_LOCKS, Walk


@contextmanager
def session(engine, profile, url, out, query="?autostart=1&download=never"):
    args = CHROMIUM_ARGS if engine.name == "chromium" else []
    launch = {}
    if engine.name == "webkit" and sys.platform == "darwin":
        # Start the packaged browser directly so the inspector pipes belong to the
        # process Playwright manages across consecutive profile launches.
        frameworks = Path(engine.executable_path).parent
        binary = frameworks / "Playwright.app/Contents/MacOS/Playwright"
        if binary.is_file():
            launch = dict(executable_path=str(binary), env=os.environ | {
                "DYLD_FRAMEWORK_PATH": str(frameworks), "DYLD_LIBRARY_PATH": str(frameworks),
            })
    options = dict(args=args, viewport={"width": 960, "height": 760}, **launch)
    if launch:
        from playwright.sync_api import TimeoutError as LaunchTimeout
        for attempt in range(3):
            try:
                ctx = engine.launch_persistent_context(str(profile), timeout=30000, **options)
                break
            except LaunchTimeout:
                if attempt == 2:
                    raise
                print("WebKit timed out opening a profile. Retrying browser launch.", flush=True)
    else:
        ctx = engine.launch_persistent_context(str(profile), **options)
    try:
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.on("dialog", lambda dialog: dialog.accept())
        page.goto(url + query)
        page.wait_for_function("window.fs7player && fs7player.%s()" % ("started" if "autostart" in query else "ready"),
                               timeout=120000)
        yield Walk(page, out)
    finally:
        ctx.close()


def gil(w):
    return int.from_bytes(w.js("a => fs7player.ram(a, 4)", R.GIL), "little")


def set_gil(w, amount):
    w.js("([a, b]) => fs7player.poke(a, b)", [R.GIL, list(amount.to_bytes(4, "little"))])


def menu(w):
    w.js("fs7player.openSheet()")
    w.page.click('button[data-tab="saves"]')


def new_game_from_menu(w):
    w.js("fs7player.openSheet()")
    w.page.click('button[data-tab="start"]')
    w.page.locator("#quick li").filter(has_text="New game").get_by_text("Go", exact=True).click()
    w.page.wait_for_function("document.querySelector('#sheet').hidden")


def native_save(w, amount, rep):
    w.js("fs7player.quickStart(fs7player.release().quick.find(s => s.id.endsWith('reactor-bridge')))")
    assert w.until(lambda: w.game()["idle"], 30)
    w.page.wait_for_timeout(3000)
    field = w.game()["field"]
    set_gil(w, amount)
    locks = w.u16(MENU_LOCKS) & 0xFCFF
    w.js("([a,b]) => fs7player.poke(a,b)", [MENU_LOCKS, list(locks.to_bytes(2, "little"))])
    w.press("triangle", 240, 1800)
    w.press("up", 190, 750)
    w.press("circle", 220, 1600)
    written = w.until(lambda: w.js("fs7player.card().then(c => c[128] === 81 && c[0x2000] === 83 && c[0x2001] === 67)"),
                      50, lambda: w.press("circle", 150, 1100), "FF7 Save, Slot 1, File 01")
    if not written:
        w.shot("save-menu-timeout")
    rep.ok("FF7 writes File 01", written, f"field {field}, {amount} gil")
    return field


def native_continue(w, field, amount, rep):
    w.page.wait_for_timeout(1500)
    w.js("fs7player.setSpeed(2)")
    ok = w.until(lambda: w.game()["idle"] and w.game()["field"] == field, 100,
                 lambda: w.press("circle", 140, 700), "Continue, Slot 1, File 01")
    w.js("fs7player.setSpeed(1)")
    rep.ok("Continue restores field and exact gil", ok and gil(w) == amount, f"field {w.game()['field']}, {gil(w)} gil")


AUTO = "?download=never&autosave=3"


def autosaved(w, after=None):
    """Wait for an autosave newer than `after` (an ISO time); its time."""
    ok = w.until(lambda: (w.js("fs7player.autosaves()")["latest"] or "") > (after or ""), 20)
    return w.js("fs7player.autosaves()")["latest"] if ok else None


def autosave_checks(engine, profile, url, out, rep):
    """T632: the autosave survives an abrupt close and Resume restores it; starting fresh keeps the
    previous one; a failed browser write stays quiet."""
    with session(engine, profile, url, out, AUTO) as w:
        rep.ok("a new browser offers no Resume", not w.js("fs7player.offering()"))
        w.page.click("#overlay-go")
        w.page.wait_for_function("fs7player.started()")
        w.js("fs7player.quickStart(fs7player.release().quick.find(s => s.id.endsWith('reactor-bridge')))")
        assert w.until(lambda: w.game()["idle"], 30)
        set_gil(w, 777777)
        first = autosaved(w)
        rep.ok("autosave written while playing", bool(first), first)
        latest = autosaved(w, first)
        rep.ok("autosave keeps rolling", bool(latest), latest)
    with session(engine, profile, url, out, AUTO) as w:          # the last context closed without warning
        rep.ok("the start screen offers Resume", w.until(lambda: w.js("fs7player.offering()"), 10)
               and w.page.is_visible("#overlay-resume"))
        w.page.mouse.click(20, 120)                                      # a tap beside the offer starts nothing
        w.page.wait_for_timeout(500)
        rep.ok("a stray tap doesn't start fresh while Resume is offered", not w.js("fs7player.started()"))
        w.page.click("#overlay-resume")
        w.page.wait_for_function("fs7player.started()")
        rep.ok("Resume restores the exact gil", w.until(lambda: gil(w) == 777777, 15), gil(w))
        rep.ok("Resume restores the disc", w.js("fs7player.diskIndex()") == 0)
        resumed = autosaved(w)
    with session(engine, profile, url, out, AUTO) as w:
        assert w.until(lambda: w.js("fs7player.offering()"), 10)
        w.page.click("#overlay-go")                                       # start fresh instead
        w.page.wait_for_function("fs7player.started()")
        fresh = autosaved(w, resumed)
        saves = w.js("fs7player.autosaves()")
        rep.ok("starting fresh keeps the last session's autosave", bool(fresh) and (saves["previous"] or "") >= resumed, saves)
        w.js("fs7player.loadAutosave(true)")
        rep.ok("the previous autosave loads", w.until(lambda: gil(w) == 777777, 15), gil(w))
        menu(w)
        rep.ok("Saves lists both autosaves", w.page.locator("#autos li").count() == 2)
        w.js("fs7player.closeSheet()")
        w.js("""() => { const put = IDBObjectStore.prototype.put;
            IDBObjectStore.prototype.put = function(v,k) { const request = put.call(this,v,k);
              if (k === 'state:auto') this.transaction.abort(); return request; }; }""")
        before = w.js("fs7player.autosaves()")["latest"]
        w.js("fs7player.autosave()")
        failed = w.until(lambda: w.js("fs7player.autosaves()")["error"], 15)
        quiet = "Save failed" not in (w.page.inner_text("#toast") if w.page.is_visible("#toast") else "")
        after = w.js("fs7player.autosaves()")
        rep.ok("a failed autosave write is quiet and keeps the last one", bool(failed) and quiet
               and after["latest"] == before, after)


def run(browser, out):
    from playwright.sync_api import sync_playwright
    rep = Report()
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / f"saves-{browser}.json"
    # An interrupted rerun must not leave the previous run's green report in place.
    receipt.unlink(missing_ok=True)
    card_gil, slot_gil, offline_gil = 456789, 123456, 654321
    with serve() as url, tempfile.TemporaryDirectory(prefix="fs7-save-check-") as profiles, sync_playwright() as pw:
        engine = getattr(pw, browser)
        source, other = Path(profiles) / "source", Path(profiles) / "other"
        with session(engine, source, url, out) as w:
            release = w.js("() => { const r = fs7player.release(); return {version: r.version, commit: r.commit_full}; }")
            w.page.route("**/api/sync/*/card", lambda r: r.fulfill(status=503))
            w.js("""() => { const put = IDBObjectStore.prototype.put;
                IDBObjectStore.prototype.put = function(v,k) { const request = put.call(this,v,k);
                  if (k === 'card' && !window.abortedCard) { window.abortedCard = true; this.transaction.abort(); }
                  return request; }; }""")
            field = native_save(w, card_gil, rep)
            rep.ok("native card recovery exercised a failed browser write", w.until(lambda: w.js("!!window.abortedCard"), 8))
            w.js("fs7player.openSheet()")
            w.page.click('button[data-tab="settings"]')
            w.page.fill("#set-name", "Save check")
            w.page.locator("#set-name").dispatch_event("change")
            menu(w)
            set_gil(w, slot_gil - 1)
            w.js("fs7player.saveSlot(1)")
            set_gil(w, slot_gil)
            w.js("Promise.all([fs7player.saveSlot(1), fs7player.loadSlot(1)])")
            rep.ok("loading during an overwrite restores the new slot", gil(w) == slot_gil, gil(w))
            menu(w)
            w.js("fs7player.saveSlot(2)")
            w.page.route("**/api/sync/*/state/*", lambda r: r.fulfill(status=503))
            set_gil(w, offline_gil)
            w.js("fs7player.saveSlot(2)")
            rep.ok("failed upload identifies the local copy", "Copy to the mini failed" in w.page.inner_text("#toast"))
            w.page.click("#card-up")
            w.page.wait_for_function("document.querySelector('#toast').textContent.includes('will retry')")
            rep.ok("rejected card upload reports failure", True)
            # Abort a real IndexedDB write transaction. The prior slot must survive a browser restart.
            w.js("""() => { const put = IDBObjectStore.prototype.put;
                IDBObjectStore.prototype.put = function(v,k) { const request = put.call(this,v,k);
                  if (k === 'state:2') this.transaction.abort(); return request; }; }""")
            set_gil(w, 888)
            w.page.locator("#slots li").nth(1).get_by_text("Save", exact=True).click()
            w.page.wait_for_function("document.querySelector('#toast').textContent.startsWith('Save failed')")
            rep.ok("aborted local write reports failure", True)
        with session(engine, source, url, out) as w:
            native_continue(w, field, card_gil, rep)
            w.js("fs7player.loadSlot(2)")
            rep.ok("browser restart retains offline overwrite and rolls back aborted write", gil(w) == offline_gil, gil(w))
            w.page.reload()
            w.page.wait_for_function("window.fs7player && fs7player.started()", timeout=120000)
            w.js("fs7player.loadSlot(2)")
            rep.ok("page reload retains slot", gil(w) == offline_gil, gil(w))
            disc_two = w.js("fs7player.release().quick.find(s => s.disc === 2 && s.state)")
            if disc_two:
                w.js("s => fs7player.quickStart(s)", disc_two)
                set_gil(w, 222222)
                w.js("fs7player.saveSlot(3)")
                rep.ok("disc two state saved on its own disc", w.js("fs7player.diskIndex()") == 1)
            else:
                rep.ok("disc two save and remote restore", False, "release has no Disc 2 quick start")
            for disc in (2, 3):
                w.js("fs7player.openSheet()")
                w.page.click('button[data-tab="start"]')
                w.page.locator("#discs button").nth(disc - 1).click()
                w.page.wait_for_function("i => fs7player.diskIndex() === i", arg=disc - 1)
                new_game_from_menu(w)
                rep.ok(f"New game from Disc {disc} puts Disc 1 in the drive",
                       w.js("fs7player.stats()")["disk_index"] == 0)
            before_demo = w.js("fs7player.card().then(c => Array.from(c))")
            demo = w.js("fs7player.release().quick.find(s => s.kind === 'card')")
            if demo:
                w.js("s => fs7player.quickStart(s)", demo)
                menu(w)
                rep.ok("demo card cannot replace the personal backup", w.page.is_disabled("#card-up"))
                w.page.click("#card-back")
                w.page.wait_for_function("document.querySelector('#sheet').hidden")
                rep.ok("returning from the demo restores the complete personal card",
                       w.js("fs7player.card().then(c => Array.from(c))") == before_demo)
                w.js("s => fs7player.quickStart(s)", demo)
                new_game_from_menu(w)
                rep.ok("New game leaves the demo with the personal card and Disc 1",
                       w.js("fs7player.stats()")["disk_index"] == 0
                       and w.js("fs7player.card().then(c => Array.from(c))") == before_demo)
                w.js("s => fs7player.quickStart(s)", demo)
                demo_bytes = w.js("fs7player.card().then(c => Array.from(c))")
                demo_disc = w.js("fs7player.stats()")["disk_index"]
                w.page.route("**/quick/broken.state.gz", lambda route: route.fulfill(body=b"short"))
                w.js("fs7player.quickStart({title:'Broken',state:'broken.state.gz',disc:1})")
                rep.ok("a broken story shortcut leaves the demo disc and card inserted",
                       w.js("fs7player.stats()")["disk_index"] == demo_disc
                       and w.js("fs7player.card().then(c => Array.from(c))") == demo_bytes)
                w.js("fs7player.quickStart(fs7player.release().quick.find(s => s.id.endsWith('reactor-bridge')))")
                menu(w)
                rep.ok("story quick start leaves the demo with the personal card and backups enabled",
                       w.page.is_enabled("#card-up") and w.js("fs7player.stats()")["disk_index"] == 0
                       and w.js("fs7player.card().then(c => Array.from(c))") == before_demo)
            else:
                rep.ok("personal card recovery after the demo", False, "release has no demo memory card")
        with session(engine, other, url, out) as w:
            menu(w)
            row = w.page.locator("#card-others li", has_text="Save check: slot 1")
            row.get_by_text("Load", exact=True).click()
            rep.ok("fresh profile loads last successful remote slot", w.until(lambda: gil(w) == slot_gil, 10), gil(w))
            menu(w)
            w.page.locator("#card-others li", has_text="Save check: slot 2").get_by_text("Load", exact=True).click()
            rep.ok("offline slot is backed up after restart", w.until(lambda: gil(w) == offline_gil, 10), gil(w))
            menu(w)
            if disc_two:
                w.page.locator("#card-others li", has_text="Save check: slot 3").get_by_text("Load", exact=True).click()
                rep.ok("remote state inserts disc two before restoring", w.until(lambda: gil(w) == 222222, 15)
                       and w.js("fs7player.diskIndex()") == 1)
                menu(w)
            card = w.page.locator("#card-others li", has_text="Save check's memory card").get_by_text("Use it here")
            card.click()
            w.page.wait_for_function("document.querySelector('#toast').textContent.startsWith('Using Save check')")
            before = w.js("fs7player.card().then(c => Array.from(c))")
            w.page.route("**/api/sync/*/card", lambda r: r.fulfill(status=200, body=b"short"))
            card.click()
            w.page.wait_for_function("document.querySelector('#toast').textContent.includes('invalid PlayStation')")
            rep.ok("incomplete import preserves the inserted card", before == w.js("fs7player.card().then(c => Array.from(c))"))
        with session(engine, other, url, out) as w:
            native_continue(w, field, card_gil, rep)
        autosave_checks(engine, Path(profiles) / "auto", url, out, rep)
    result = {"browser": browser, "release": release, "ok": all(r["ok"] for r in rep.rows), "checks": rep.rows}
    receipt.write_text(json.dumps(result, indent=2))
    return result["ok"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--browser", choices=("chromium", "webkit"), default="chromium")
    ap.add_argument("--out", type=Path, default=config.OUT / channel() / "player-check")
    args = ap.parse_args()
    return 0 if run(args.browser, args.out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
