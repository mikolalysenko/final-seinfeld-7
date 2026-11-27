"""Movie handoffs into field panoramas, explicitly declared per Cine movie.

A movie's frame replaces its unwalkable field panorama. This is separate from
small sign/decal edits: the declared tile budget permits a movie-sized region,
while the same native texel sharing, palette and tile coverage checks still
apply. Never change walkmesh, layers, depth or tile layout.
"""
from pathlib import Path
import re
import os
import subprocess
import tomllib
import numpy as np

from .. import background, lzss
from .cuts import resolve

KEYS = {'map', 'plane', 'at', 'frame', 'size', 'fade_bottom', 'tile_limit'}


def validate(data):
    if set(data) != KEYS:
        raise ValueError(f'field-still keys must be {sorted(KEYS)}')
    if not re.fullmatch(r'[A-Z0-9_]{1,12}', data['map']):
        raise ValueError('invalid field map')
    if data['plane'] != 'layer0':
        raise ValueError('field stills only replace the opaque background layer')
    if not isinstance(data['at'], list) or len(data['at']) != 2 or any(type(v) is not int or v < 0 for v in data['at']):
        raise ValueError('at must be two nonnegative pixel coordinates')
    if data['size'] != [320, 224]:
        raise ValueError('field still must match a 320x224 movie viewport')
    for key in ('frame','fade_bottom','tile_limit'):
        if type(data[key]) is not int:
            raise ValueError(f'{key} must be an integer')
    if data['frame'] < 0 or not 0 <= data['fade_bottom'] <= 32 or not 1 <= data['tile_limit'] <= 320:
        raise ValueError('invalid frame, fade or tile budget')
    return data


def still(video: Path, frame: int):
    raw = subprocess.check_output([
        'ffmpeg','-v','error','-i',str(video),'-vf',f'select=eq(n\\,{frame}),scale=320:224',
        '-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'])
    if len(raw) != 320*224*3:
        raise ValueError(f'{video}: frame {frame} is missing')
    return np.frombuffer(raw,np.uint8).reshape(224,320,3).copy()


def patch_pixels(old, image, at, fade_bottom):
    """Construct a bounded opaque edit; feather only its bottom into the old rock.

    No changes outside the declared rectangle. The lower navigable field and
    all other planes remain native.
    """
    x,y=at;h,w=image.shape[:2]
    total=h+fade_bottom
    if x+w > old.shape[1] or y+total > old.shape[0]:
        raise ValueError('movie handoff exceeds the field panorama')
    out=np.empty((total,w,4),np.uint8);out[:h,:,:3]=image;out[:,:,3]=255
    # Keep the whole movie viewport exact. Blend below it, where the field
    # camera scrolls, so pre/post-roll cannot reveal a different bottom strip.
    for j in range(fade_bottom):
        row=h+j
        a=(fade_bottom-1-j)/max(1,fade_bottom-1)
        out[row,:,:3]=np.clip(image[-1]*a+old[y+row,x:x+w,:3]*(1-a),0,255)

    return out


def apply_mod(disc, mod: Path, log=print, *, dry_run=False):
    problems=[]
    for path in sorted((mod/'movies/cine').glob('*/field-still.toml')):
        try:
            data=validate(tomllib.loads(path.read_text()))
            name=data['map']
            try:
                disc.entry(f'FIELD/{name}.MIM')
            except KeyError:
                continue
            recipe=mod/'movies'/f'{path.parent.name}.toml'
            spec=tomllib.loads(recipe.read_text())
            video=resolve(spec['video'],recipe.parent)
            if not video.exists() and os.environ.get('FS7_MISSING_MOVIES')=='keep':
                log(f"movie field handoff {name}: FF7's own background stays (not here: {video})")   # T634
                continue
            image=still(video,data['frame'])
            bg=background.Background.from_disc(disc,name)
            old=np.asarray(bg.plane_image(bg.planes()[data['plane']]))
            rgba=patch_pixels(old,image,data['at'],data['fade_bottom'])
            edit=background.Edit(str(path),data['plane'],tuple(data['at']),rgba)
            report=background.Report()
            targets=background.plan(bg,[edit],report,tile_limit=data['tile_limit'])
            if not report.problems:
                background.apply_edits(bg,targets,report)
            if report.problems:
                raise ValueError('; '.join(report.problems))
            if not dry_run:
                raw=background.pack_mim(bg.mim_raw,bg.vram)
                disc.replace(f'FIELD/{name}.MIM',lzss.compress(raw),f'{path.parent.name} field handoff: {report.summary()}')
            log(f'movie field handoff {name}: {report.summary()}')
        except (OSError,KeyError,TypeError,ValueError,subprocess.CalledProcessError) as exc:
            problems.append(f'{path}: {exc}')
    return problems
