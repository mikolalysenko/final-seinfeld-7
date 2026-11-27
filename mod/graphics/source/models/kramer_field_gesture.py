"""Kramer's brief forest greeting on the final tall party companion.

Only YUFY1-06's seventh map-specific clip is imported; endpoints, frame count,
root translations and every unselected clip remain native.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,copy,hashlib,json,shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7.fieldmodel import Library,views,rig
from fs7.fieldmodel.gltf import export
from fs7.fieldmodel.importer import import_all
from fs7.fieldmodel.animation_import import angles,encode_field,select_clips
from fs7.preview.sources import _DISCS
from fs7.preview.gltfmodel import sample,quat_matrix
from kramer_motion import align


def build(source,out):
    source,dest=Path(source),Path(out);slot=7
    dest.parent.mkdir(parents=True,exist_ok=True)
    scratch=TemporaryDirectory(prefix='kramer-gesture-',dir=dest.parent)
    party=Path(scratch.name)/'YUFI.glb';shutil.copyfile(source,party)
    try:
        base=_DISCS.get(None,1);r=import_all(Library(base),[party],party_maps=['FIELD/YUFY1.BSX']);lib=Library(base,overrides=r.files);v=copy.deepcopy(views(lib,'YUFY1-06')[0]);old=v.animations[slot];rotations=[];translations=[]
        for f in range(old.frames):
         pose=old.pose(f);mats=np.asarray(rig.globals_(v.bones,pose));w=float(np.interp(f,[0,9,17,34,43,old.frames-1],[0,.1,1,1,.1,0]));world=[];rr=[]
         wiggle=.08*np.sin((f-17)*1.2) if 17<=f<=34 else 0
         desired={7:[-.35,.94,.04],9:[-.30,.95,.03],10:[.30,.95+wiggle,-.02],2:[.065,1,-.02],3:[.08,1,.04]}
         for i,(length,parent,_)in enumerate(v.bones):
          pr=np.eye(3)if parent<0 else world[parent];rot,tr=pose[i];mat=pr@rig.rotation(*rot)
          if i in desired:
           target=align(mats[i,:3,:3],desired[i]);qa=rig.quaternion(mats[i,:3,:3]);qb=rig.quaternion(target)
           mat=quat_matrix(sample(np.array([0.,1.]),np.asarray([qa,qb]),np.array([w]),'LINEAR',True))[0]
          new=angles(pr.T@mat,256,rot,1) if w else rot;rr.append(new);world.append(pr@rig.rotation(*new))
         rotations.append(rr);translations.append([x[1]for x in pose])
        v.animations[slot]=encode_field(rotations,translations,old);export(v,dest,lib.normals);select_clips(dest,dest,[v.anim_names[slot]],map_only=True)
        return {'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                'clip':v.anim_names[slot],'frames':old.frames,'map_only':True}
    finally:
        scratch.cleanup();_DISCS.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();print(json.dumps(build(args.source,args.out),indent=2))
