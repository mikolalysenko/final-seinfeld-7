"""Transfer the shared Newman body to the final-duel rig and its native eye atlas.

The duel has no coat-tail chains: side panels follow thighs, the back follows
pelvis. Copy already baked colours without relighting. Its own clips and native
8bpp TIM remain intact. Apply newman_letter_opener.py afterward.
"""
import argparse
import hashlib
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake,templates
from surface_finish import finish


def build(donor,source,out):
    donor=Path(donor);source=Path(source);out=Path(out)
    if templates._read_glb(source)[0]['extras']['fs7']['model']!='ENEMY332':raise ValueError('Expected ENEMY332 target')
    if templates._read_glb(donor)[0]['extras']['fs7']['model']!='SEFIROS':raise ValueError('Expected shared SEFIROS donor')
    dref=intake.load_reference(intake.resolve('battle-SEFIROS'));scene=intake.read_scene(donor);lengths,_,_=intake.input_lengths(scene,dref);intake.reproportion(dref,lengths)
    ref=intake.load_reference(intake.resolve('battle-ENEMY332'))
    normal={1:1,2:2,21:21,23:23,24:24,25:25,26:26,34:28,35:29,36:30,37:31,40:34,41:35,42:36,45:39,46:40,47:41}
    newlengths={normal[b]:v for b,v in lengths.items()if b in normal};intake.reproportion(ref,newlengths);parts=[]
    for bone,target in {**normal,28:23,30:28,32:21}.items():
     joint=scene.skeleton.bone_numbers()[bone]
     for material in set(scene.tris.mat[scene.tris.joint[:,0]==joint]):
      take=(scene.tris.joint[:,0]==joint)&(scene.tris.mat==material);pos=scene.tris.pos[take].copy();col=intake.linear_to_srgb(scene.tris.col[take])*255;mat=scene.materials[material].name;uv=None
      if bone in [28,30,32]:pos+=ref.joint(21)-dref.joint(21)
      else:pos=(pos-dref.joint(bone))@dref.bones[bone][:3,:3]@ref.bones[target][:3,:3].T+ref.joint(target)
      if mat.startswith('ff7_tex'):
       uv=scene.tris.uv[take].copy();uv[:,:,0]=(128+24+(uv[:,:,0]*176-15)/33*82)/128;uv[:,:,1]=(30+(uv[:,:,1]*64-14)/17*44)/248;mat='ff7_tex_pal0'
      parts.append(intake.Part(target,pos,col,uv,mat))
    parts=intake.hide_unused(ref,parts);ref.starter=source;raw=out.with_suffix('.raw.glb');intake.write_gltf(ref,parts,raw,None,{'author':'codex-models','concept':'CA-20-newman','recipe':'mod/graphics/source/models/newman_duel.py','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'donor_sha256':hashlib.sha256(donor.read_bytes()).hexdigest(),'status':'WIP'})
    doc,blob=templates._read_glb(raw);doc['extras']['fs7_kit']={'lit':True};doc['extras'].pop('fs7_surface_finish',None);templates._write_glb(raw,doc,blob);result=finish(raw,out);raw.unlink();return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--donor',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();print(build(a.donor,a.source,a.out))
