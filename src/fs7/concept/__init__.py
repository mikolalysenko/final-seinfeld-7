"""Concept art from the briefs with an image model (T115; docs/ART.md "Generating concept art").

brief (briefs, T114) -> prompt (style direction, sheet layout, traits, references) -> guard (likeness and
branding lint) -> models (OpenAI Images, Codex, local FLUX.2) -> store (candidates on the NAS, spend ledger)
-> run (export picks to mod/graphics/concept/, mark the board's concept stage ready). CLI: cli.py.
"""
