# Final Seinfeld 7. `make help` for targets.
UV ?= uv
FS7 = $(UV) run fs7

.PHONY: help setup check disk tasks discs unpack text scenes build build1 demo demo-save debug-room patches release-patches test test-all boot-test scenarios scenario-test testcore core beetle-core loadbench accurate-check hw-check wasm-core studio play play-smoke play-ui-check play-scenes play-tour install-play uninstall-play player player-check player-save-check install-player uninstall-player release release-refresh player-walk media github-release clean
help:
	@grep -E '^[a-z0-9-]+:.*## ' Makefile | sed 's/:.*## /\t/'

setup: ## install Python deps (uv)
	$(UV) sync
discs: ## extract + verify the three base discs from the ROM library
	$(FS7) discs
unpack: ## unpack every asset into work/assets (raw, decoded, PNGs, maps, text)
	$(FS7) unpack
text: ## refresh just the text dumps in work/assets/common/text
	$(FS7) unpack --only text
scenes: ## list maps and warp entry points (work/scenes-disc1.json)
	$(FS7) scenes
build: ## build all three patched discs + m3u into out/<branch>/
	$(FS7) build
build1: ## build disc 1 only
	$(FS7) build --disc 1
demo: ## Demo: Reactor's own disc 1: build disc 1, then a copy with mod/demo's field edits -> out/demo/ on main, out/<branch>/demo/ (the regular discs carry none; docs/DEMO.md)
	$(FS7) build --disc 1
	$(FS7) build --demo
demo-save: ## Demo: Reactor's memory card, played and saved on the demo disc (make demo first) -> next to it (IMAGE=... for another demo disc; docs/DEMO.md)
	$(UV) run python -m fs7.demo save $(IMAGE)
debug-room: ## disc 1 where New Game opens FF7's own debug room
	$(FS7) build --disc 1 --variant debug-room
patches: ## xdelta patches base disc -> this branch's build (make build first), checksums, m3u, player guide -> out/<branch>/patches/ (docs/PATCHING.md)
	$(FS7) patches
release-patches: ## the same for the latest release, from its CHDs -> out/release/<version>/patches/ (make release writes them itself)
	$(FS7) patches --release latest
check: testcore ## the gate before landing work: lint mod/art/tasks, every review card renders, fast tests
	$(FS7) check
	$(FS7) review verify
	$(UV) run pytest -q -m "not slow"
disk: ## what the ROM hack keeps on the local disk (docs/DISK.md); `uv run fs7 disk --clean` frees the safe part
	$(FS7) disk
tasks: ## show the task board (open + claimed)
	$(FS7) task list
test: testcore ## fast tests (unit, real-disc checks, play server)
	$(UV) run pytest -q -m "not slow"
test-all: testcore ## everything, including disc builds and headless boots (~3 min)
	$(UV) run pytest -q
audio-check: ## build disc 1, record every music cue and its FF7 neighbour in the emulator, compare levels
	$(FS7) build --disc 1
	$(FS7) music loudness
boot-test: ## build disc 1 and boot it headless: New Game, relocation, warps (docs/PLAY.md)
	$(UV) run pytest -q tests/test_boot.py
SCENARIO_JOBS ?= 3
scenarios: ## run every game-logic scenario on this branch's build, SCENARIO_JOBS emulators at once -> out/<branch>/scenarios/ (docs/TESTING.md)
	$(FS7) scenario run --jobs $(SCENARIO_JOBS)
scenario-test: ## build disc 1 and run one case of each scenario in pytest (slow)
	$(UV) run pytest -q tests/test_scenarios.py
testcore: build/testcore.dylib
build/testcore.dylib: tests/testcore/testcore.c
	@mkdir -p build && cc -shared -O2 -Wall -o $@ $<
core: ## fetch + build the PCSX ReARMed libretro core (pinned)
	tools/build_core.sh
beetle-core: ## Beetle PSX (Mednafen) for the accurate-emulator check of the discs (pinned; docs/PLAY.md "Fast loading")
	tools/build_beetle_core.sh
loadbench: ## loading times in frames on this branch's disc 1, accurate drive vs fast loading -> out/<branch>/loadbench/ (IMAGE=work/disc/ff7-disc1.cue for FF7)
	$(UV) run python -m fs7.emu.loadbench $(IMAGE) --groups field,battle,world,menu,continue,movie,av
accurate-check: ## the disc in Beetle PSX, no speedups: boot, opening movie, map loads, battles, save + Continue (make beetle-core first)
	FS7_CORE=$${FS7_BEETLE:-$$($(UV) run python -c 'from fs7 import config; print(config.LOCAL / "cores" / "mednafen_psx_libretro.dylib")')} $(UV) run python -m fs7.emu.loadbench --modes accurate $(IMAGE) --groups field,battle,world,continue,movie --check
hw-check: ## full PS1 real-hardware audit: static R3000A/SPU + physical CD-ROM/MDEC + Beetle PSX multi-BIOS/reverb/Snaps/spells/stress/cdstream (make beetle-core first)
	$(FS7) hwcheck $(IMAGE)
	$(UV) run python -m fs7.emu.hwtest $(IMAGE)
wasm-core: ## build the release player's emulator: the same PCSX ReARMed commit as WebAssembly (emsdk on the NAS cache)
	tools/build_wasm_core.sh
studio: ## browse/edit dialog, battle, text, images, maps, builds on http://127.0.0.1:8472
	$(FS7) studio
play: ## run the streaming play/debug server on http://127.0.0.1:8470
	$(FS7) play
play-smoke: ## build disc 1, start a play server, load a scene, send input, get frames, switch leader, save (docs/PLAY.md)
	$(UV) run python -m fs7.play.smoke
play-ui-check: ## the play page in headless Chromium: phone touch pad, gamepad, keyboard, links (Playwright; docs/PLAY.md)
	$(PLAYWRIGHT) python -m fs7.play.uicheck --serve
play-scenes: ## prepare this branch's build for the scene library: every chapter scene and tested movie state
	$(UV) run python -m fs7.play.library warm
TOUR_BUILD ?= main
play-tour: ## prepare the play page's Playtest tour (summons, conditions, leads, re-made movies on every disc) for TOUR_BUILD, then its contact sheet
	$(UV) run python -m fs7.play.tour warm --build $(TOUR_BUILD) || true
	$(UV) run python -m fs7.play.tour sheet --build $(TOUR_BUILD)
	$(UV) run python -m fs7.play.tour export --build $(TOUR_BUILD)
	$(UV) run python -m fs7.play.tour list --build $(TOUR_BUILD)
install-play: ## start the play server for a session (GUI workspace + tailnet HTTPS :8470)
	deploy/install-play.sh
uninstall-play: ## stop it again: agent, GUI workspace and :8470 proxy
	deploy/install-play.sh --remove
player: ## serve the release player on http://127.0.0.1:8473 (the game runs in the browser; docs/PLAY.md)
	$(FS7) player
PLAYWRIGHT = $(UV) run --with playwright==1.64.1
# WebKit memory-maps its frameworks. Use Playwright's local browser cache for this
# runner so a network filesystem fault cannot terminate the renderer on macOS.
SAVE_WEBKIT = $(UV) run --with playwright==1.65.2
OUT_RELEASE = out/release/$$($(UV) run python -c 'import json; print(json.load(open("out/release/latest.json"))["folder"])')
player-check: ## the release player in headless Chromium and WebKit: boot, touch pad, keyboard, gamepad -> out/<branch>/player-check/
	$(PLAYWRIGHT) python -m fs7.play.player.check --serve
	PLAYWRIGHT_BROWSERS_PATH=$${PLAYWRIGHT_BROWSERS_PATH:-$$HOME/nas/mini/cache/fs7-player/ms-playwright} $(PLAYWRIGHT) python -m fs7.play.player.check --serve --browser webkit
player-save-check: ## native Continue and quick slot recovery across browser restarts, offline writes and devices
	$(PLAYWRIGHT) python -m fs7.play.player.savecheck --browser chromium
	PLAYWRIGHT_SKIP_BROWSER_GC=1 $(SAVE_WEBKIT) playwright install webkit
	$(SAVE_WEBKIT) python -m fs7.play.player.savecheck --browser webkit
media: ## marketing media from the trailer's takes and the opening's title render -> release/github/media/ (tools/media.py)
	$(UV) run python tools/media.py
github-release: ## the public GitHub repo: one squashed commit per release (VERSION=x.y.z: + a GitHub Release with the patch zip from out/release/x.y.z/patches; GHPAGES=1 also syncs gh-pages) or source update, no internal docs (PUSH=1 pushes; AGENTS.md)
	$(UV) run python tools/github_release.py $(if $(VERSION),--version $(VERSION),) $(if $(GHPAGES),--gh-pages,) $(if $(GHPAGES_RELEASE),--gh-pages-release $(GHPAGES_RELEASE),) $(if $(PUSH),--push,)
release: ## the release: all three discs of current main as CHD + m3u, demo card, quick starts, changelog -> out/release/<version>/ (the player's default)
	$(FS7) release
release-refresh: ## after more lands on main (e.g. a dialog pass): one step, a new release of current main (discs, demo card, quick starts); the player switches to it
	$(FS7) release
player-walk: ## a real playthrough of the latest release in the player (boot, New Game, intro, first battle, Junior Mint, save, reload, Continue) -> out/release/<version>/walk/ (needs make player running; studio Playtest tab)
	$(PLAYWRIGHT) python -m fs7.play.player.walk --url http://127.0.0.1:8473/ --out $(OUT_RELEASE)/walk
install-player: ## keep the release player up for phones (GUI workspace + tailnet HTTPS :8473)
	deploy/install-player.sh
uninstall-player: ## stop it: agent, GUI workspace and :8473 proxy
	deploy/install-player.sh --remove
clean: ## remove local build scratch (play-image clones, test core)
	rm -rf build/play build/testcore.dylib build/*.log
