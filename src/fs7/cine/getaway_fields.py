"""Park the chase vehicles on the roadside using ROADEND's original depth tiles."""
import numpy as np
from PIL import Image

from .. import background as bg, lzss
from ..preview.model import from_field
from ..preview.render import render_frame


def parked_sprite(vehicle, size):
    """Render the native mesh from the field camera's elevated rear quarter."""
    picture = render_frame(from_field(vehicle, None), anim=0, yaw=220, pitch=30,
                           lighting=False, floor=False, dither=False, background=(255, 0, 255))
    pixels = np.asarray(picture)
    picture.putalpha(Image.fromarray((pixels != (255, 0, 255)).any(axis=2)))
    picture = picture.crop(picture.getbbox())
    picture.thumbnail(size, Image.Resampling.LANCZOS)
    pixels = np.array(picture)
    # The stopped vehicles are lit by the same blue evening light as the highway.
    pixels[:, :, :3] = pixels[:, :, :3] * (.68, .74, .84)
    return pixels


def parked_getaway(disc, archive):
    field = bg.Background.from_disc(disc, 'ROADEND')
    x0, y0, _, _ = field.extent()
    sprites = {1: (215, 176, (25, 16)), 17: (253, 193, (36, 30))}
    vehicles = {i: (1 if t.depth_id >= 848 else 17) for i, t in enumerate(field.tiles)
                if t.layer == 1 and 656 <= t.depth_id <= 864}
    lamps = {i for i, t in enumerate(field.tiles) if t.layer == 1 and t.blend and t.param == 1}
    if len(vehicles) != 11 or len(lamps) != 8:
        raise ValueError('unexpected ROADEND parked vehicle tile layout')
    hidden = {field.tiles[i].index for i in vehicles.keys() | lamps}
    road = np.array(field.compose(tiles=[t for t in field.draw_order() if t.index not in hidden]))
    targets = {}
    for i in vehicles.keys() | lamps:
        t = field.tiles[i]
        if bg.palette(field.vram, t)[0] != 0:
            raise ValueError('ROADEND vehicle tile needs transparent index zero')
        targets[i] = np.zeros((t.size, t.size, 4), dtype=np.uint8)
        if i in vehicles:
            x, y = t.x - x0, t.y - y0
            # FF7 omits the strip of asphalt behind each silhouette. Continue its
            # texture along the painted lane, only where the vehicle left a hole.
            tile = road[y:y+t.size, x:x+t.size]
            holes = (tile[:, :, 3] == 0) & (bg.texels(field.vram, t) != 0)
            yy, xx = np.nonzero(holes)
            for dy, dx in zip(yy, xx):
                for steps in range(32, 80):
                    # Sample toward the far end of the lane to avoid the next vehicle.
                    near = road[y+dy-round(steps*.76), x+dx-steps]
                    if near[3]:
                        targets[i][dy, dx] = near
                        break
    for slot, (left, top, size) in sprites.items():
        sprite = parked_sprite(archive.view(slot), size)
        h, w = sprite.shape[:2]
        covered = np.zeros((h, w), bool)
        for i, owner in vehicles.items():
            if owner != slot:
                continue
            t = field.tiles[i]
            x, y = t.x-x0, t.y-y0
            a, b, c, d = max(x, left), max(y, top), min(x+t.size, left+w), min(y+t.size, top+h)
            if a >= c or b >= d:
                continue
            part = sprite[b-top:d-top, a-left:c-left]
            opaque = part[:, :, 3] >= 128
            targets[i][b-y:d-y, a-x:c-x][opaque] = part[opaque]
            covered[b-top:d-top, a-left:c-left] |= opaque
        if np.any((sprite[:, :, 3] >= 128) & ~covered):
            raise ValueError(f'parked vehicle {slot} exceeds its native road tiles')
    # Check aliasing and fit the new colours using every affected tile. The
    # decal quantiser paints RGB; explicitly write transparency to the gaps.
    targets = {i: target for i, target in targets.items()
               if bg._changed(bg.rgba(bg.texels(field.vram, field.tiles[i])), target).any()}
    report = bg.Report()
    bg.apply_edits(field, targets, report)
    if report.problems:
        raise ValueError('; '.join(report.problems))
    for i, target in targets.items():
        tile = field.tiles[i]
        indices = bg.indices(field.vram, tile)
        indices[target[:, :, 3] < 128] = 0
        bg.put_indices(field.vram, tile, indices)
    return lzss.compress(bg.pack_mim(field.mim_raw, field.vram))
