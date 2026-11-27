"""Kramer-specific field idle, walking and running on the tall native rig.

Native leg timing and floor contact are retained. The idle is explicitly
retimed to a 60-frame loop; only the three party-owned clips are selected.
Map-only gestures are authored separately with a final party companion.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,copy,hashlib,json,shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from fs7.fieldmodel import Library,rig
from fs7.fieldmodel.importer import import_all
from fs7.fieldmodel.gltf import export,Gltf,Writer
from fs7.fieldmodel.animation_import import angles,encode_field
from fs7.preview.sources import _DISCS,_field_view
from fs7.preview.model import from_field
from fs7.preview.render import posed
from kramer_motion import align


def build(source,out):
    src,out=Path(source),Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    scratch=TemporaryDirectory(prefix='kramer-motion-',dir=out.parent)
    p=Path(scratch.name)
    try:
        (p/'body').mkdir(exist_ok=True);canonical=p/'body/YUFI.glb';shutil.copyfile(src,canonical)
        base=_DISCS.get(None,1);res=import_all(Library(base),[canonical],party_maps=[]);lib=Library(base,overrides=res.files);v=copy.deepcopy(_field_view(lib,'YUFI','own'));m=from_field(v,lib.normals)
        for slot,old in enumerate(v.animations):
         rotations=[];translations=[];n=60 if slot==0 else old.frames
         for f in range(n):
          original=old.pose(f%old.frames);base_m=np.asarray(rig.globals_(v.bones,original));phase=2*np.pi*f/n
          desired={};world=[];pose=[]
          if slot==0:
           # Weight resting on one leg, raised shoulder and small puzzled head turn.
           desired={1:[.025,1,.025],2:[.055+.012*np.sin(phase),1,-.02],3:[.025,1,.04],9:[-.13,-.98,.14],10:[-.09,-.92,.37],14:[.16,-.97,.13],15:[.12,-.97,.22]}
          else:
           swing=np.sin(phase);run=slot==2
           desired={2:[.035+.018*np.sin(phase),1,-(.12 if run else .025)],3:[.015,1,.03],9:[-.18,-.96,(.65 if run else .38)*swing],14:[.15,-.97,-(.60 if run else .34)*swing],10:[-.10,-(.45 if run else .83),.60+(.12 if run else .14)*swing],15:[.13,-(.50 if run else .85),.55-(.12 if run else .16)*swing]}
          for i,(length,parent,_)in enumerate(v.bones):
           parent_rot=np.eye(3)if parent<0 else world[parent]
           rot,tr=original[i];mat=parent_rot@rig.rotation(*rot)
           if i in desired:mat=align(base_m[i,:3,:3],desired[i])
           if i==3 and slot==0:mat=rig.rotation(0,round(3*np.sin(phase)),0)@mat
           new=angles(parent_rot.T@mat,256,rot,1);pose.append((new,tr));world.append(parent_rot@rig.rotation(*new))
          matrices=np.asarray(rig.globals_(v.bones,pose));oldfloor=float(posed(m,base_m)[:,:,1].max());newfloor=float(posed(m,matrices)[:,:,1].max())
          rot,tr=pose[0];tr=(tr[0],tr[1]+round(oldfloor-newfloor),tr[2]);pose[0]=(rot,tr)
          rotations.append([x[0]for x in pose]);translations.append([x[1]for x in pose])
         v.animations[slot]=encode_field(rotations,translations,old)
        native=p/'motion-native.glb';export(v,native,lib.normals)
        g=Gltf(src);a=Gltf(native);doc=copy.deepcopy(g.doc);w=Writer();intake._compact(doc,g.buffer(0),w);node_of={node.get('name'):i for i,node in enumerate(doc['nodes'])}
        for an in a.doc['animations']:
         dst=copy.deepcopy(an)
         for sampler in dst['samplers']:
          for key in ['input','output']:
           accessor=sampler[key];sampler[key]=w.accessor(a.accessor(accessor),a.doc['accessors'][accessor]['type'],target=None)
         for channel in dst['channels']:channel['target']['node']=node_of[a.doc['nodes'][channel['target']['node']]['name']]
         slot=next(i for i,old in enumerate(doc['animations'])if old['name']==dst['name']);doc['animations'][slot]=dst
        doc.setdefault('extras',{})['fs7_animation_import']={'version':1,'clips':['yufi-0','yufi-1','yufi-2'],'retime':['yufi-0']}
        doc.setdefault('extras',{})['fs7_kramer_field_motion']={'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'recipe':'mod/graphics/source/models/kramer_field_motion.py','clips':['yufi-0','yufi-1','yufi-2'],'idle_frames':60,'status':'WIP'}
        for k,value in doc.items():
         if k not in ['buffers','bufferViews','accessors']:w.doc[k]=value
        w.save(out)

        return {'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'output':str(out),'clips':['yufi-0','yufi-1','yufi-2']}
    finally:
        scratch.cleanup()
        _DISCS.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();print(json.dumps(build(args.source,args.out),indent=2))
