"""Original Lil Jerry cargo-ship disguise on its separate upright skeleton.

Blue uniform and helmet follow the scene's existing disguise, with the current
rooster's head, dropped wing tips and short tail. No borrowed body meshes.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'src'))
from fs7 import config,intake
from fs7.preview import rigs
from geometry import oval,loft,taper,feather,crest

parser=argparse.ArgumentParser();parser.add_argument('--revision',default='r02');args=parser.parse_args()
ref=intake.load_reference(intake.resolve('lil-jerry/field/RED-SAILOR'))
mats=ref.original.poses(0)[0];j=mats[:,:3,3];parts=[];used=set()
BLUE=(35,63,125);DARKBLUE=(20,37,79);STEEL=(124,133,142);BLACK=(28,29,32)
BODY=(153,62,31);WING=(126,45,25);TAIL=(28,54,43);RED=(207,32,30);GOLD=(231,169,48)

def emit(b,tris,rgb):
    t=np.asarray(tris,float)
    t=t[np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-7]
    if not len(t):return
    inv=np.linalg.inv(mats[b]);local=(t@inv[:3,:3].T+inv[:3,3])@rigs.C.T/512
    world=local@ref.bones[b][:3,:3].T+ref.bones[b][:3,3]
    norm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12)
    light=np.array([.35,-.8,-.5]);light/=np.linalg.norm(light)
    colour=np.repeat(((.85+.15*np.maximum(0,norm@light))[:,None]*rgb)[:,None,:],3,axis=1)
    parts.append(intake.Part(b,world,colour,None,'vertex colour'));used.add(b)

emit(1,loft([[0,-365,24],[0,-470,24]],[(120,85),(100,80)],[1,0,0],[0,0,1],6),BLUE)
emit(2,loft([[0,-470,24],[0,-565,20],[0,-620,15]],[(100,80),(140,100),(120,85)],[1,0,0],[0,0,1],6),BLUE)
emit(2,loft([[0,-472,24],[0,-492,24]],[(115,100),(115,100)],[1,0,0],[0,0,1],6),BLACK)
# Gold buckle and two diagonal lapels read at the field camera's scale.
emit(2,[[[-13,-492,-66],[13,-473,-66],[13,-492,-66]],[[-13,-492,-66],[-13,-473,-66],[13,-473,-66]]],GOLD)
for s in (-1,1):
    t=np.array([[s*100,-617,-65],[s*18,-501,-63],[s*47,-603,-75]])
    if s>0:t=t[[0,2,1]]
    emit(2,[t],DARKBLUE)

emit(3,oval([0,-697,-20],[165,175,180],n=8,rings=4),BODY)
emit(3,taper([0,-698,-96],[0,-676,-205],[26,0],4),GOLD)
emit(3,oval([0,-629,-102],[33,73,44],n=4,rings=3),RED)
# A low blue helmet dome, front brim and a small comb visible above the beak.
emit(3,loft([[0,-751,-8],[0,-826,3],[0,-875,12]],[(113,121),(100,104),(39,47)],[1,0,0],[0,0,1],6),BLUE)
emit(3,loft([[0,-749,-77],[0,-769,-77]],[(108,83),(108,83)],[1,0,0],[0,0,1],4),DARKBLUE)
emit(3,crest([[0,-748,-116],[0,-789,-126],[0,-814,-112],[0,-780,-100],[0,-790,-83],[0,-748,-86]],10),RED)
for s in (-1,1):
    x=s*73
    eye=np.array([[x,-737,-85],[x,-734,-44],[x,-714,-63]])
    pupil=np.array([[x+s,-734,-70],[x+s,-734,-58],[x+s,-716,-64]])
    if s>0:eye=eye[[0,2,1]];pupil=pupil[[0,2,1]]
    emit(3,[eye],GOLD);emit(3,[pupil],BLACK)

for upper,elbow,hand,s in [(6,7,8,1),(11,12,13,-1)]:
    emit(upper,taper(j[upper],j[elbow],[47,40],4),BLUE)
    emit(upper,oval(j[upper]+[0,-28,0],[140,85,130],n=4,rings=3),STEEL)
    for k in (-1,1):
        emit(elbow,feather(j[elbow]+[s*k*12,0,0],j[hand]+[s*(k*15+12),32,0],38,normal=(s,0,-.25)),WING)
    emit(hand,feather(j[hand]+[0,-12,0],j[hand]+[s*13,75,-15],48,normal=(s,0,-.25)),BODY)

for thigh,shin,foot,s in [(15,16,17,1),(19,20,21,-1)]:
    emit(thigh,taper(j[thigh],j[shin],[66,42],4),BLUE)
    emit(shin,taper(j[shin],j[foot],[25,24],3),BLACK)
    emit(foot,oval(j[foot]+[0,24,-40],[90,72,175],n=4,rings=3),BLACK)

# Keep the feather tail compact; the long lion-tail tip joints stay hidden.
for s in (-1,1):
    emit(23,feather(j[23]+[s*14,-12,0],j[23]+[s*24,-74,137],36,normal=(s,0,0),bend=8),TAIL)
for b in sorted(ref.meshed-used):emit(b,rigs.tetra(j[b],.5),BLUE)
out=config.OUT/f'task-T156/models/lil-jerry-sailor-{args.revision}.glb'
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','concept':'CA-15-lil-jerry-r06-01','source':'original cargo-ship disguise'}))
print('triangles',sum(len(p.pos) for p in parts),'parts',len(used),'file',out)
