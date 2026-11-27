"""Original field-scale Lil Jerry; deliberate low-detail surfaces, not a decimated battle mesh."""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'src'))
from fs7 import config,intake
from fs7.preview import rigs
from geometry import oval,loft,taper,feather,crest
parser=argparse.ArgumentParser();parser.add_argument('--revision')
parser.add_argument('--model',choices=('RED','RED-CLOSEUP'),default='RED');args=parser.parse_args()
HI=args.model=='RED-CLOSEUP'
revision=args.revision or ('r01' if HI else 'r09')
author=intake.load_reference(intake.resolve('lil-jerry/field/RED'))
ref=intake.load_reference(intake.resolve('lil-jerry/field/'+args.model)) if HI else author
mats=author.original.poses(1)[0];j=mats[:,:3,3];parts=[];used=set()
BODY=(153,62,31);HACKLE=(195,88,32);WING=(126,45,25);TAIL=(28,54,43);RED=(207,32,30);GOLD=(231,169,48);DARK=(24,20,16)

def emit(b,tris,rgb,uv=None,material='vertex colour'):
    t=np.asarray(tris,float)
    if not len(t):return
    t=t[np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-7]
    inv=np.linalg.inv(mats[b]);local=(t@inv[:3,:3].T+inv[:3,3])@rigs.C.T/512
    world=local@ref.bones[b][:3,:3].T+ref.bones[b][:3,3]
    norm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12)
    light=np.array([.35,-.8,-.5]);light/=np.linalg.norm(light)
    colour=np.repeat(((.85+.15*np.maximum(0,norm@light))[:,None]*rgb)[:,None,:],3,axis=1)
    parts.append(intake.Part(b,world,colour if uv is None else np.full_like(colour,255),uv,material));used.add(b)

emit(1,oval([0,-315,210],[185,200,225],n=6,rings=5),BODY)
emit(2,oval([0,-315,-55],[240,270,430],n=8 if HI else 6,rings=6 if HI else 5),BODY)
emit(2,oval(j[3]+[0,-30,80],[160,220,200],(25,0,0),n=5,rings=4),HACKLE)
emit(3,loft([j[3],[30,-360,-340]],[(75,65),(45,45)],[1,0,0],[0,-1,0],6 if HI else 4),HACKLE)
emit(3,oval([30,-360,-385],[100,105,120],n=8 if HI else 6,rings=5),BODY)
emit(3,taper([30,-348,-440],[30,-332,-495],[18,0],4),GOLD)
emit(3,crest([[30,-390,-380],[30,-403,-437],[30,-455,-425],[30,-423,-396],[30,-460,-368],[30,-408,-333]],12),RED)
# Preserve the starter eye material so the field engine can swap its blink frames.
for side in (-1,1):
    x=30+side*49
    v=np.array([[x,-395,-427],[x,-395,-385],[x,-355,-385],[x,-355,-427]],float)
    uv=np.array([[0,0],[1,0],[1,1],[0,1]],float)
    faces=np.array([[0,1,2],[0,2,3]])
    if side>0:faces=faces[:,[0,2,1]]
    emit(3,v[faces],(255,255,255),uv[faces],'eye')

if HI:
    for side in (-1,1):emit(3,oval([30+side*10,-300,-427],[18,61,31],n=6,rings=4),RED)
else:emit(3,oval([30,-300,-427],[27,61,31],n=4,rings=3),RED)
for upper,elbow,wrist,paw,side in [(6,7,8,9,1),(12,13,14,15,-1)]:
    emit(upper,feather(j[upper]+[-side*45,-20,15],j[elbow],55,normal=(side*.5,0,-.85)),WING)
    for k in range(3):
        emit(elbow,feather(j[elbow]+[side*(k-1)*7,-8,(k-1)*7],
                          [side*(123+k*22),-30,-225+k*42],34,normal=(side*.5,0,-.85)),
             WING if k%2 else BODY)

for thigh,hock,shank,foot,side in [(17,18,19,20,1),(26,27,28,29,-1)]:
    emit(thigh,oval((j[thigh]+j[hock])/2,[90,155,100],n=5 if HI else 4,rings=4),BODY)
    emit(hock,taper(j[hock],j[shank],[15,12],4),GOLD)
    emit(shank,taper(j[shank],j[foot]+[0,45,0],[12,10],4),GOLD)
    c=j[shank]*.3+j[foot]*.7
    v=c+np.array([[-14,-8,-12],[14,-8,-12],[14,8,-12],[-14,8,-12]])
    emit(shank,[v[[0,2,1]]],(229,223,190))
    emit(shank,[v[[0,3,2]]],RED)
    for k in (-1,0,1):emit(foot,taper(j[foot]+[0,50,-15],j[foot]+[k*28,63,-95+abs(k)*15],[8,0],3),GOLD)
# Two compact black-green sickles; the battle mesh carries the extra tip segments.
for side in (-1,1):
    a=[side*20,-350,300];mid=[side*25,-442,367];tip=[side*26,-378,432]
    emit(22,feather(a,tip,44,normal=(side,0,0),bend=25),TAIL)
for b in sorted(ref.meshed-used):emit(b,rigs.tetra(j[b],.5),BODY)
out=config.OUT/f'task-T156/models/lil-jerry-{args.model}-{revision}.glb'
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','concept':'CA-15-lil-jerry-r06-01','rig':'lil-jerry-field','source':'original field-scale rooster surfaces'}))
print('triangles',sum(len(p.pos) for p in parts),'parts',len(used),'file',out)
