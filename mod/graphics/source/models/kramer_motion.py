"""Kramer's adult standing pose on the named battle hierarchy.

Author on the imported final geometry so floor correction and weapon attachment
are measured in the same native units that the engine renders. This exports an
explicit selected glTF override; the production importer is still authoritative.
"""
from pathlib import Path
import argparse
import copy
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import battlemodel as bm, intake
from fs7.fieldmodel.gltf import Gltf,Writer
from fs7.fieldmodel.animation_import import angles
from fs7.preview.model import from_battle
from fs7.preview.render import posed
from fs7.preview.sources import _DISCS


def align(rotation,axis):
    """Keep a bone's twist while aiming its local +Z along a world direction."""
    a=rotation[:,2];b=np.asarray(axis,float);b/=np.linalg.norm(b)
    v=np.cross(a,b);c=float(a@b)
    if c < -.999999:
        u=rotation[:,0]
        delta=2*np.outer(u,u)-np.eye(3)
    else:
        skew=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        delta=np.eye(3)+skew+skew@skew/(1+c)
    return delta@rotation


def standing(model,old,phase=0,gesture=0,step=4):
    pos,rot=old
    base=model.skeleton.rest(rot,pos)
    # Z points opposite each native negative-length limb. Up is native -Y.
    desired={1:[0,1,.025],2:[.07,1,-.035],3:[.025,1,.035],
        7:[-.42,.91,0],8:[-1,0,.03],15:[.42,.91,0],16:[1,0,-.03],
        9:[-.10,-.985,.14],10:[-.08,-.88,.47],
        17:[.16,-.97,.18],18:[-.12,-.55,.83],
        20:[-1,0,0],26:[1,0,0],
        21:[-.13,-.985,.10],22:[-.015,-.99,-.10],
        27:[.13,-.975,-.18],28:[-.015,-.96,.28]}
    desired[2][0]+=.006*np.sin(phase)+.10*gesture
    desired[9]=np.asarray(desired[9])*(1-gesture)+np.array([-.55,-.40,.74])*gesture
    desired[10]=np.asarray(desired[10])*(1-gesture)+np.array([-.12,.45,.89])*gesture
    desired[3][2]+=.008*np.sin(phase+.3)
    out=[];world=[]
    for i,b in enumerate(model.skeleton.bones):
        parent=world[b.parent] if i else np.eye(3)
        matrix=parent@bm.rotation(rot[i])
        if i in desired:matrix=align(base[i][:3,:3],desired[i])
        if i==3:matrix=bm.rotation((0,round(gesture*100),0))@matrix
        # Preserve native feet flat on the floor and a natural wrist relation.
        if i in [23,24,25,29,30,31]:matrix=base[i][:3,:3]
        local=parent.T@matrix
        r=angles(local,4096,rot[i],step)
        r=tuple((int(round(x/step))*step+2048)%4096-2048 for x in r)
        out.append(r);world.append(parent@bm.rotation(r))
    return (tuple(pos),out)


def build(source,out):
    base=bm.load(_DISCS.get(None,1),'YUFI')
    native,report=bm.import_gltf(base,Path(source));model=copy.deepcopy(native)
    body,weapons,errors=native.clips()
    if errors:raise ValueError(errors)
    section,old=body[0];wi,weapon=weapons[0]
    preview=from_battle(native,weapon=None)
    original_floor=float(posed(preview,preview.poses(0)[0])[:,:,1].max())
    op,orr=old.frames[0];old_j=native.skeleton.rest(orr,op)
    wp,wr=weapon.frames[0];wm=np.eye(4);wm[:3,:3]=bm.rotation(wr[0]);wm[:3,3]=wp
    grip=np.linalg.inv(old_j[19])@wm
    frames=[];weapon_frames=[];count=30
    for f in range(count):
        p,r=standing(native,old.frames[0],2*np.pi*f/count,step=1<<old.key)
        mats=np.asarray(native.skeleton.rest(r,p))
        low=float(posed(preview,mats)[:,:,1].max())
        p=(p[0],int(round(p[1]+original_floor-low)),p[2])
        mats=np.asarray(native.skeleton.rest(r,p))
        wm=mats[19]@grip
        wrot=angles(wm[:3,:3],4096,weapon.frames[0][1][0],1<<weapon.key)
        wrot=tuple((x+2048)%4096-2048 for x in wrot)
        frames.append((p,r));weapon_frames.append((tuple(int(round(x))for x in wm[:3,3]),[wrot]))
    def encode(seq,key):
        for i in range(len(seq)):
            p,r=seq[i]
            if i==0:r=[tuple((x+2048)%4096-2048 for x in rr)for rr in r]
            else:r=[tuple(a+(b-a+2048)%4096-2048 for a,b in zip(ra,rb))for ra,rb in zip(seq[i-1][1],r)]
            seq[i]=(p,r)
        return bm.Animation(key,seq,len(seq)).encode()
    model.sections[section]=encode(frames,old.key)
    model.sections[wi]=encode(weapon_frames,weapon.key)
    selected=['anim00']
    # Enter and leave the reused action poses through the new idle. Internal
    # attack/casting/throwing clips retain their authored timing and trajectories.
    entry={3,5,15,16,18,26}
    leave={4,5,15,17,18,29}
    from fs7.preview.gltfmodel import sample,quat_matrix
    def mix(a,b,t):
        qa=np.asarray(bm._quat(bm.rotation(a)));qb=np.asarray(bm._quat(bm.rotation(b)))
        return quat_matrix(sample(np.array([0.,1.]),np.array([qa,qb]),np.array([t]),'LINEAR',True))[0]
    for slot in sorted(entry|leave|{2}):
        section,clip=body[slot];wi,wclip=weapons[slot]
        changed=[];equipped=[];n=len(clip.frames)
        for f,(op,orr)in enumerate(clip.frames):
            w=max(max(0,1-f/3) if slot in entry else 0,
                  max(0,1-(n-1-f)/3) if slot in leave else 0)
            base_j=np.asarray(native.skeleton.rest(orr,op))
            if slot==2:
                gesture=float(np.interp(f,[0,8,17,28,37,n-1],[0,.15,1,.85,.2,0]))
                pos,rot=standing(native,old.frames[0],f*.15,gesture,1<<clip.key)
                target_floor=original_floor
            elif w:
                rot=[angles(mix(a,b,w),4096,a,1<<clip.key)for a,b in zip(orr,frames[0][1])]
                pos=(op[0],round(op[1]+w*(frames[0][0][1]-old.frames[0][0][1])),op[2])
                target_floor=float(posed(preview,base_j)[:,:,1].max())
            else:
                changed.append((op,orr));equipped.append(wclip.frames[min(f,len(wclip.frames)-1)]);continue
            mats=np.asarray(native.skeleton.rest(rot,pos))
            floor=float(posed(preview,mats)[:,:,1].max())
            pos=(pos[0],round(pos[1]+target_floor-floor),pos[2]);mats=np.asarray(native.skeleton.rest(rot,pos))
            wp,wr=wclip.frames[min(f,len(wclip.frames)-1)];wm=np.eye(4);wm[:3,:3]=bm.rotation(wr[0]);wm[:3,3]=wp
            wm=mats[19]@grip if slot==2 else mats[19]@np.linalg.inv(base_j[19])@wm
            wrot=angles(wm[:3,:3],4096,wr[0],1<<wclip.key)
            changed.append((pos,rot));equipped.append((tuple(int(round(x))for x in wm[:3,3]),[wrot]))
        model.sections[section]=encode(changed,clip.key);model.sections[wi]=encode(equipped,wclip.key)
        selected.append(f'anim{slot:02d}')
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    native_path=bm.export(model,out.parent/(out.stem+'-native'),glb=True)
    # Transfer selected channels onto the authored mesh file. Native export emits
    # only the equipped weapon; replacing the entire GLB would lose 15 book slots.
    g=Gltf(Path(source));author=Gltf(native_path);writer=Writer();doc=copy.deepcopy(g.doc)
    intake._compact(doc,g.buffer(0),writer)
    node_of={n.get('name'):i for i,n in enumerate(doc['nodes'])}
    for selected_name in selected:
        src=next(a for a in author.doc['animations'] if a['name']==selected_name)
        dst=copy.deepcopy(src)
        for sampler in dst['samplers']:
            for key in ['input','output']:
                a=sampler[key];sampler[key]=writer.accessor(author.accessor(a),author.doc['accessors'][a]['type'],target=None)
        for channel in dst['channels']:
            name=author.doc['nodes'][channel['target']['node']]['name']
            channel['target']['node']=node_of[name]
        slot=next(i for i,a in enumerate(doc['animations']) if a['name']==selected_name)
        doc['animations'][slot]=dst
    doc.setdefault('extras',{})['fs7_animation_import']={'version':1,'clips':selected,'retime':['anim00']}
    for k,v in doc.items():
        if k not in ['buffers','bufferViews','accessors']:writer.doc[k]=v
    writer.save(out)
    rebuilt,rep=bm.import_gltf(base,out)
    return {'animations':rep.animations,'footprint':bm.footprint(rebuilt).heap,
            'budget':bm.budget_problems(base,rebuilt),'frames':count,'floor':original_floor}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args()
    try:print(build(args.source,args.out))
    finally:_DISCS.close()
