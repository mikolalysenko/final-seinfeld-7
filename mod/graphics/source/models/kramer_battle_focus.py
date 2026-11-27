"""Retarget the native close-up attachment to Kramer's taller head tip.

Only authoring metadata changes here. The battle importer validates and writes
attachment slot zero, retaining all geometry, textures, scripts and animations.
"""
from pathlib import Path
import argparse,copy,hashlib,sys
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf,Writer


def build(source,out):
    source,out=Path(source),Path(out)
    g=Gltf(source);doc=copy.deepcopy(g.doc);w=Writer()
    intake._compact(doc,g.buffer(0),w)
    extras=doc.setdefault('extras',{})
    extras.setdefault('fs7',{})['focus_bone']='bone04'
    extras['fs7_focus_anchor']={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'recipe':'mod/graphics/source/models/kramer_battle_focus.py',
        'reason':'Tall adult Kramer needs the full head and hair visible in native close-ups'}
    for key,value in doc.items():
        if key not in ('buffers','bufferViews','accessors'):w.doc[key]=value
    out.parent.mkdir(parents=True,exist_ok=True);w.save(out)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();print(build(args.source,args.out))
