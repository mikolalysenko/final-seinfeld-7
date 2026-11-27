"""Original rooster geometry on Lil Jerry's chosen wing-drop rig, production WIP.
Rounded breast, layered wing primaries, toes, comb and short tail follow CA-15 r06.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import config,intake
from fs7.preview import rigs
from geometry import oval,loft,taper,feather,crest
parser=argparse.ArgumentParser();parser.add_argument('--revision',default='r09')
parser.add_argument('--equipped-combs',action='store_true');args=parser.parse_args()
ref=intake.load_reference(intake.resolve('lil-jerry/battle/RED13'))
mats=ref.original.poses(0)[0];j=mats[:,:3,3];parts=[];used=set()
BODY=(143,56,30);BREAST=(113,43,24);HACKLE=(190,87,32);WING=(129,48,27)
TAIL=(26,49,40);RED=(207,34,32);GOLD=(224,163,48);DARK=(26,22,16)

def emit(b,tris,rgb,adjust=True):
    t=np.asarray(tris,float);t=t[np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-7]
    if adjust and b in (5,15):
        t+=np.array([0,40,0])
        b=5  # wattles follow the head; original jaw pivot opens a visible gap
    inv=np.linalg.inv(mats[b]);local=(t@inv[:3,:3].T+inv[:3,3])@rigs.C.T/512
    world=local@ref.bones[b][:3,:3].T+ref.bones[b][:3,3]
    norm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12)
    light=np.array([.35,-.8,-.5]);light/=np.linalg.norm(light)
    colour=np.repeat(((.78+.22*np.maximum(0,norm@light))[:,None]*rgb)[:,None,:],3,axis=1)
    parts.append(intake.Part(b,world,colour,None,'ff7_color'));used.add(b)

# Plump farm-rooster body; rump and breast move with their own original joints.
emit(1,oval([0,-235,55],[215,210,225],n=8,rings=5),BODY)
emit(3,oval([0,-225,-135],[250,235,320],n=8,rings=6),BODY)
emit(4,loft([[0,-245,-220],[0,-260,-305],[0,-270,-399]],[(96,70),(68,58),(52,52)],[1,0,0],[0,-1,0],8),HACKLE)
emit(5,oval([0,-310,-445],[104,112,126],n=8,rings=5),BODY)
emit(5,oval([0,-270,-405],[90,145,85],n=6,rings=5),HACKLE)
# Pointed upper/lower beak and black mouth line.
emit(5,taper([0,-298,-490],[0,-282,-541],[18,1],5),GOLD)
emit(5,feather([0,-280,-493],[0,-282,-534],11,normal=(0,-1,0)),(105,62,18))
# A solid comb with four scallops, not a zero-thickness card.
if not args.equipped_combs:
    emit(5,crest([[0,-337,-449],[0,-342,-490],[0,-379,-481],[0,-361,-463],[0,-395,-445],[0,-367,-427],[0,-386,-409],[0,-345,-398]],12),RED)
for side in (-1,1):
    emit(5,oval([side*49,-320,-463],[7,22,22],n=6,rings=3),GOLD)
    emit(5,oval([side*53,-321,-466],[4,11,11],n=5,rings=3),DARK)
    emit(5,feather([side*52,-331,-481],[side*53,-329,-448],5,normal=(side,0,0)),BREAST)
    emit(15,oval([side*10,-258,-480],[15,63,30],n=6,rings=4),RED)
    # Three long neck hackles over a continuous neck, each one original geometry.
    for k in range(3):
        emit(4,feather([side*(28+k*17),-311+k*10,-365+k*22],[side*(52+k*18),-235+k*10,-285+k*22],25,normal=(side,0,0)),HACKLE if k%2 else BODY)
# Wings ride the front-leg chain: upper coverts overlap the lower primaries.
for chain,side in [([17,18,19,20,21],1),([23,24,25,26,27],-1)]:
    emit(chain[0],oval([side*123,-220,-175],[65,145,170],(-20,0,0),n=6,rings=4),WING)
    # Coverts on upper arm, long primaries on elbow; wrists carry the trailing fringe.
    for k in range(3):
        emit(chain[0],feather(j[chain[0]]+[side*(36+k*9),-20,(k-1)*12],
                             j[chain[1]]+[side*(k-1)*8,0,(k-1)*8],40,normal=(side*.5,0,-.85)),BODY)
    for k in range(5):
        emit(chain[1],feather(j[chain[1]]+[side*(5+k*4),-10,(k-2)*5],
                             [side*(122+k*16),-15,-345+k*34],30,normal=(side*.5,0,-.85)),
             WING if k%2 else (155,60,27))
    for k in range(2):
        emit(chain[2],feather(j[chain[2]]+[side*(25+k*14),-30,0],
                             j[chain[-1]]+[side*(28+k*16),2,-45+k*20],22,
                             normal=(side*.5,0,-.85)),WING)
# Hind thighs, scaly shanks, red/white bands, three toes and one rear spur.
for chain,side in [([29,30,31,32,33],1),([42,43,44,45,46],-1)]:
    a,b,c,d,e=chain
    emit(a,oval((j[a]+j[b])/2,[83,150,95],n=6,rings=4),BODY)
    for x,y in zip(chain[1:-1],chain[2:]):emit(x,taper(j[x],j[y],[12,9],5),GOLD)
    at=j[c]*.3+j[d]*.7
    emit(c,taper(at+[0,-5,0],at+[0,5,0],[15,15],6),(214,211,181))
    emit(c,taper(at+[0,-7,0],at+[0,-3,0],[16,16],6),RED)
    for k in (-1,0,1):
        emit(e,taper(j[e]+[0,3,-8],j[e]+[k*27,5,-75+abs(k)*12],[7,2],4),GOLD)
    emit(d,taper(j[d]+[0,0,8],j[d]+[side*7,-14,35],[7,1],4),GOLD)
# Short black-green sickles rise only a little above the rump. No red flame.
emit(35,oval([0,-285,177],[100,112,135],n=6,rings=4),TAIL)
for side in (-1,0,1):
    a=np.array([side*23,-296,185]);mid=np.array([side*29,-365,255]);tip=np.array([side*30,-305,322])
    emit(35,feather(a,mid,26,normal=(side or 1,0,0)),TAIL)
    emit(35,feather(mid,tip,23,normal=(side or 1,0,0)),(33,60,50))
# Remove every unmapped original mesh, including the distant lion tail segments.
for b in sorted(ref.meshed-used):emit(b,rigs.tetra(j[b],.5),BODY,adjust=False)
out=config.OUT/f'task-T156/models/lil-jerry-RED13-{args.revision}.glb'
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','concept':'CA-15-lil-jerry-r06-01','rig':'lil-jerry-battle','source':'original rounded body and layered feather surfaces'}))
print('triangles',sum(len(p.pos) for p in parts),'parts',len(used),'file',out)
