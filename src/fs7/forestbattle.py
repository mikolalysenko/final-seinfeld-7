"""Fit the playable rooster to each level of FF7's forest encounter."""

from . import battlemodel as bm, lzss

# The enemy action scripts address these 14 animation slots. The pose, hit
# reaction, jumps and attacks come from Red XIII's corresponding body and comb.
PARTY_CLIPS = (0, 1, 7, 8, 2, 0, 7, 8, 16, 17, 18, 20, 21, 22)


def _timed(clip, enemy):
    frames = []
    origin = enemy.frames[0][0]
    for i, (movement, _) in enumerate(enemy.frames):
        point, rotations = clip.frames[min(i, len(clip.frames) - 1)]
        # Keep the enemy's stage traversal and the rooster's local motion.
        pos = tuple(p + end - start for p, end, start in zip(point, movement, origin))
        frames.append((pos, rotations))
    return bm.Animation(clip.key, frames).encode()


def _vertex_colours(bird):
    # Enemy353 has a different face atlas in VRAM. Keep its allocation and
    # sample the party model's few textured polygons into Gouraud colours.
    tim, _, _, _, clut_y = bird.texture()
    x, y = bird.texture_image_offset()
    palettes = {}
    for bone in bird.skeleton.bones:
        if bone.mesh is None:
            continue
        def footprint(poly):
            points = tuple(bone.mesh.vertices[i] for i in poly.v)
            if len(points) == 4:  # walk the strip perimeter in winding order
                points = (points[0], points[1], points[3], points[2])
            return min(points[k:] + points[:k] for k in range(len(points)))

        backings = {footprint(p): p for p in bone.mesh.polys if p.kind.startswith("c") and p.code not in bm.SEMI}
        replaced = set()
        for polygon in bone.mesh.polys:
            if polygon.kind not in ("tt", "tq"):
                continue
            palette = ((polygon.clut >> 6) & 0x1ff) - clut_y
            if palette not in palettes:
                palettes[palette] = tim.to_image(palette).convert("RGBA")
            image = palettes[palette]
            samples = [image.getpixel(((u-x) % image.width, (v-y) % image.height)) for u, v in polygon.uv]
            backing = backings.get(footprint(polygon))
            if backing is not None:
                # Bake the textured cutout and its backing into a single opaque packet.
                colours = {bone.mesh.vertices[i]: rgb for i, rgb in zip(backing.v, backing.rgb)}
                polygon.rgb = tuple(s[:3] if s[3] else colours[bone.mesh.vertices[i]]
                                    for i, s in zip(polygon.v, samples))
                replaced.add(id(backing))
            else:
                polygon.rgb = tuple(s[:3] for s in samples)
            polygon.kind = "ct" if polygon.kind == "tt" else "cq"
            polygon.code = 0x30 if polygon.kind == "ct" else 0x38
        bone.mesh.polys = [p for p in bone.mesh.polys if id(p) not in replaced]


def apply(disc, mod, log):
    if not (mod / "story/lab.toml").is_file():
        return
    bird = bm.BattleModel.parse(lzss.decompress(disc.read("ENEMY6/RED13.LZS")), "RED13")
    body, comb, errors = bird.clips()
    if errors:
        raise ValueError(errors)
    _vertex_colours(bird)
    # The six levels have separate filenames, but all carry the same model.
    # Cache by file contents so a differing variant receives its own fit.
    fitted = {}
    for number in range(353, 359):
        name = f"ENEMY{number}"
        path = f"ENEMY6/{name}.LZS"
        original = disc.read(path)
        if original not in fitted:
            raw = lzss.decompress(original)
            enemy = bm.BattleModel.parse(raw, name)
            animations, weapons, errors = enemy.clips()
            if errors or set(animations) != set(range(len(PARTY_CLIPS))) or animations.keys() != weapons.keys():
                raise ValueError(f"{name}: unexpected forest enemy clips")
            enemy.skeleton = bird.skeleton
            enemy.weapons[enemy.weapon_list()[0]] = bird.weapons[bird.weapon_list()[0]]
            for i, party_clip in enumerate(PARTY_CLIPS):
                section, native = animations[i]
                enemy.sections[section] = _timed(body[party_clip][1], native)
                enemy.sections[weapons[i][0]] = _timed(comb[party_clip][1], native)
            packed = enemy.encode()
            problems = bm.budget_problems(bm.BattleModel.parse(raw, name), packed)
            if problems:
                raise ValueError(f"{name}: " + ", ".join(problems))
            fitted[original] = lzss.compress(packed)
        disc.replace(path, fitted[original], "Mystery Rooster")
    log("forest encounter: Lil Jerry in all six level variants")
