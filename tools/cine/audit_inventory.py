"""Build a full-movie review index and sampled sheets; never assign visual approval.

Run from a task worktree: uv run python tools/cine/audit_inventory.py --out out/task-T364/audit
Sheets are triage evidence, not a substitute for motion and in-game review.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from PIL import Image, ImageDraw
from fs7 import config
from fs7.cine.cuts import find


# GAME_DESIGN §9.20 supersedes these older restyling storyboards. This only
# changes replacement scope; none of these movies receives visual acceptance.
RETAIN_WEAPONS = frozenset({
    'CANONHT0', 'CANONHT1', 'FEELWIN0', 'FEELWIN1',
    'WEAPON2', 'WEAPON3', 'WEAPON4', 'WEAPON5',
})


def inventory():
    result = []
    for name, info in json.loads((config.WORK / 'movies/index.json').read_text()).items():
        brief_path = config.MOD / 'movies/storyboard' / f'{name}.md'
        brief = brief_path.read_text()
        picture = re.search(r'^Picture:.*?(?=\n\n)', brief, re.M | re.S)
        picture = picture[0].replace('\n', ' ') if picture else 'See storyboard.'
        recipe = config.MOD / 'movies' / f'{name}.toml'
        spec = tomllib.loads(recipe.read_text()) if recipe.exists() else {}
        video = spec.get('video')
        source = ((config.WORK / video[5:]) if video.startswith('work:') else recipe.parent / video) if video else config.WORK / 'movies' / name / f'{name}.mp4'
        source = source.resolve()
        with source.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        cine = (config.MOD / 'movies/cine' / name).is_dir()
        required = (picture.startswith('Picture: restyle') and name not in RETAIN_WEAPONS) or cine
        result.append(dict(name=name, discs=info['discs'], frames=info['frames'], width=info['width'], height=info['height'], camera=info['camera'],
                           shots=info['shots'], cuts=[dict(name=c.name, first=c.first, last=c.last) for c in find(name)],
                           picture=picture, scope_note=("Retain Weapon appearance per GAME_DESIGN §9.20; full movie review remains required."
                                                       if name in RETAIN_WEAPONS else
                                                       "Retain Weapons per GAME_DESIGN §9.20; human cast replacement remains required."
                                                       if name == 'FF_DAIKU' else ''),
                           source=str(source), source_sha256=digest,
                           picture_source='replacement' if video else 'original',
                           classification='existing CGI needs review' if cine else 'missing picture replacement' if required else 'retained footage needs review',
                           visual_review='pending', motion_review='pending', ingame_review='pending'))
    return result


def sheet(row, out):
    count = int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','default=nw=1:nk=1',row['source']],text=True).strip())
    row['preview_frames'] = count
    row['preview_frame_count_matches'] = count == row['frames']
    picks = sorted({min(v,count-1) for s in row['shots']+row['cuts'] for v in (s['first'], (s['first']+s['last'])//2, s['last'])})
    # Select by decoded frame number, avoiding keyframe seek inaccuracies.
    terms = [f'eq(n\\,{v})' for v in picks]
    while len(terms) > 1:
        terms = ['(' + '+'.join(terms[i:i+2]) + ')' for i in range(0,len(terms),2)]
    select = terms[0]
    cmd = ['ffmpeg','-v','error','-i',row['source'],'-vf',f'select={select},scale=320:{row["height"]},pad=320:224:0:(oh-ih)/2',
           '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-']
    raw = subprocess.check_output(cmd)
    framebytes = 320*224*3
    if len(raw) != len(picks)*framebytes:
        raise ValueError(f"{row['name']}: expected {len(picks)} frames, received {len(raw)//framebytes}")
    # Page long movies, keeping evidence readable.
    for start in range(0,len(picks),24):
        page = picks[start:start+24]
        im = Image.new('RGB',(4*320, ((len(page)+3)//4)*246),(15,15,15))
        draw = ImageDraw.Draw(im)
        for j,f in enumerate(page):
            n = start+j
            image = Image.frombytes('RGB',(320,224),raw[n*framebytes:(n+1)*framebytes])
            x,y=(j%4)*320,(j//4)*246
            im.paste(image,(x,y+22))
            draw.text((x+4,y+4),f"{row['name']} f{f} | {row['picture_source']}",fill='white')
        im.save(out/f"{row['name']}-{start//24+1:02}.jpg",quality=88)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--sheets',action='store_true')
    p.add_argument('--movies',nargs='*')
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    rows=inventory()
    (args.out/'inventory.json').write_text(json.dumps(rows,indent=2)+'\n')
    for row in rows:
        if args.sheets and (not args.movies or row['name'] in args.movies):
            sheet(row,args.out)
            print(row['name'],flush=True)
    (args.out/'inventory.json').write_text(json.dumps(rows,indent=2)+'\n')
    from collections import Counter
    print(dict(Counter(r['classification'] for r in rows)))

if __name__=='__main__': main()
