<p align="center"><img src="media/title.gif" width="480" alt="Final Seinfeld VII"></p>

Final Fantasy VII, starring Jerry, George, Elaine and Kramer. A fan parody of the
PlayStation original (USA): you bring the discs, the build patches copies of them.

**[Download the patches](https://github.com/mikolalysenko/final-seinfeld-7/releases/latest)** for your
own discs, or build them yourself below.

<p align="center">
<img src="media/screens/01-muffin-stumps.png" width="400"> <img src="media/screens/02-muffin-stumper.png" width="400">
<img src="media/screens/03-headliner.png" width="400"> <img src="media/screens/04-puffy-shirt.png" width="400">
<img src="media/screens/05-scooter-chase.png" width="400"> <img src="media/screens/06-tops-only.png" width="400">
<img src="media/screens/07-make-your-own-pizza.png" width="400"> <img src="media/screens/08-soup-nazi.png" width="400">
<img src="media/screens/09-gold-saucer.png" width="400"> <img src="media/screens/10-rocket-town.png" width="400">
<img src="media/screens/11-big-hug.png" width="400"> <img src="media/screens/12-par-five.png" width="400">
</p>

<p align="center"><img src="media/gifs/headliner.gif" width="320"> <img src="media/gifs/scooter-chase.gif" width="320"></p>

## Build

macOS or Linux, [uv](https://docs.astral.sh/uv/), `chdman` (MAME tools), `ffmpeg`, a C compiler,
and the three discs of Final Fantasy VII (USA) as Redump CHDs.

```sh
make setup
export FS7_ROMS=~/roms/psx      # "Final Fantasy VII (USA) (Disc 1).chd" ... "(Disc 3).chd"
make discs                      # extracts and checks them against config/discs.toml
uv run fs7 music fetch          # the show's sound clips the music is built from
uv run fs7 build --keep-missing-movies
```

The discs land in `out/main/`. The re-made movies are Blender renders
(`uv run fs7 cine render <MOVIE>`, then `uv run fs7 cine assemble <MOVIE>`); until you make
them, FF7's own movies play.

## Play

Apply the downloaded patches to your discs (its `README.txt` says how), or build them, then
open `final-seinfeld-7.m3u` in a PlayStation emulator (DuckStation, Beetle PSX, PCSX ReARMed).
Change discs when the game asks.

## Trailer

`mod/trailer/release.toml` is the edit; the takes are filmed in the emulator.

```sh
make core                                      # the PCSX ReARMed core it films with
uv run python tools/trailer/film.py            # the scenes in mod/trailer/scenes.toml
uv run python tools/trailer/render.py          # -> out/main/trailer/final-seinfeld-7-trailer.mp4
```

The edit reads its takes, music cues and Cameos from `$FS7_OUT/trailer/footage/`, as named
in its `[sources]`: copy the filmed scenes there, and record the cues with
`uv run fs7 music ingame` and the Cameos with `uv run fs7 summons record`.

## Screenshots

```sh
uv run python tools/media.py --out media       # the title, these screenshots and GIFs
```

Fan work, not affiliated with Square Enix or the makers of Seinfeld.
