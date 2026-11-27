"""Original faceted horse study on Rusty's chosen skeleton mapping.
The rig supplies placement/animation decisions, not finished proxy geometry.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import config,intake
from fs7.preview import rigs

parser=argparse.ArgumentParser()
parser.add_argument('--form',choices=('normal','bloated'),default='normal')
parser.add_argument('--revision',default='r02')
parser.add_argument('--fidelity',action='store_true',help='Stocky carriage-horse profiles and unlit base colours for the Gouraud intake')
args=parser.parse_args()
FAT=args.form=='bloated'
FID=args.fidelity
rig='rusty-debucho' if FAT else 'rusty-choco'
creature='DEBUCHO' if FAT else 'CHOCO0'
spec=rigs.Spec.load(rig)
ref=intake.load_reference(intake.resolve('summon/choco-mog',creature+'.BIN'))
mats=ref.original.poses(0)[0]; joints=mats[:,:3,3]
C=rigs.C
palette={k:rigs._hex(v) for k,v in spec.data['colours'].items()}
palette.update(coat=(109,57,30),mane=(48,27,19),blaze=(100,53,30),hoof=(64,56,49),brass=(187,145,63))
if FID:palette['coat']=(142,78,43)
parts=[]; used=set()

def emit(b,tris,rgb,uv=None,material='ff7_color'):
    t=np.asarray(tris,float)
    t=t[np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-7]
    inv=np.linalg.inv(mats[b]); local=(t@inv[:3,:3].T+inv[:3,3])@C.T/512
    world=local@ref.bones[b][:3,:3].T+ref.bones[b][:3,3]
    normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
    light=np.array([.35,-.8,-.5]);light/=np.linalg.norm(light)
    shades=np.ones(len(t)) if FID else .72+.28*np.maximum(0,normal@light)
    colours=np.repeat((shades[:,None]*rgb)[:,None,:],3,axis=1)
    parts.append(intake.Part(b,world,colours,uv,material));used.add(b)

def loft(centers,radii,x,z,n=8):
    centers=np.asarray(centers);x=np.asarray(x);z=np.asarray(z)
    vs=np.array([c+x*np.cos(a)*rx+z*np.sin(a)*rz for c,(rx,rz) in zip(centers,radii) for a in np.linspace(0,2*np.pi,n,endpoint=False)])
    faces=[]
    for k in range(len(centers)-1):
        for i in range(n):
            a=k*n+i; b=k*n+(i+1)%n
            faces.extend([(a,b,b+n),(a,b+n,a+n)])
    # Orient each surface away from its cross-section's centre.
    tris=[]
    for f in faces:
        t=vs[list(f)];k=min(f)//n
        center=(centers[k]+centers[min(k+1,len(centers)-1)])/2
        if np.dot(np.cross(t[1]-t[0],t[2]-t[0]),t.mean(0)-center)<0:t=t[[0,2,1]]
        tris.append(t)
    for k,sign in [(0,-1),(len(centers)-1,1)]:
        direction=(centers[-1]-centers[0])*sign
        for i in range(n):
            t=np.array([centers[k],vs[k*n+i],vs[k*n+(i+1)%n]])
            if np.dot(np.cross(t[1]-t[0],t[2]-t[0]),direction)<0:t=t[[0,2,1]]
            tris.append(t)
    return tris

def oval(c,size,rot=(0,0,0),n=8,rings=5):
    c=np.asarray(c);s=np.asarray(size)/2;r=rigs._rot(rot)
    angles=np.linspace(-np.pi/2,np.pi/2,rings)
    return loft([c+r[:,1]*np.sin(a)*s[1] for a in angles],[(np.cos(a)*s[0],np.cos(a)*s[2]) for a in angles],r[:,0],r[:,2],n)

def tube(a,b,r,flat=1,n=8):
    a=np.asarray(a);b=np.asarray(b);w=b-a;w/=np.linalg.norm(w)
    up=np.array([0.,-1,0]) if abs(w[1])<.95 else np.array([0.,0,-1])
    x=np.cross(w,up);x/=np.linalg.norm(x);z=np.cross(w,x)
    return loft([a,a+(b-a)*.2,a+(b-a)*.8,b],[(r[0]*flat,r[0]),(r[0]*flat*.96,r[0]*.96),(r[1]*flat,r[1]),(r[1]*flat*.88,r[1]*.88)],x,z,n)

def head_with_eyes(tris):
    """Split the skull at the eye bounds before overlaying its native texture.

    Matching small underlying faces avoid the PS1 ordering table drawing a
    long cheek triangle over the eyes at oblique angles. UV seams stay explicit.
    """
    skin, eyes, uv = [], [], []
    for triangle in tris:
        t=np.asarray(triangle)
        side=np.sign(np.cross(t[1]-t[0],t[2]-t[0])[0])
        remaining=list(t)
        outside=[]
        for axis,bound,sign in [(1,-1160,1),(1,-1110,-1),(2,-745,1),(2,-705,-1)]:
            yes,no=[],[]
            for a,b in zip(remaining,remaining[1:]+remaining[:1]):
                da,db=(a[axis]-bound)*sign,(b[axis]-bound)*sign
                (yes if da>=0 else no).append(a)
                if (da>=0)!=(db>=0):
                    at=a+(b-a)*da/(da-db);yes.append(at);no.append(at)
            if len(no)>2:outside.append(no)
            remaining=yes
        for polygon in outside+[remaining]:
            for i in range(1,len(polygon)-1):
                q=np.array([polygon[0],polygon[i],polygon[i+1]])
                if np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))>1e-7:skin.append(q)
        if side and len(remaining)>2:
            for i in range(1,len(remaining)-1):
                q=np.array([remaining[0],remaining[i],remaining[i+1]])
                if np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))<1e-7:continue
                uv.append(np.column_stack([(-705-q[:,2])/40*59/256,
                                           (66+(q[:,1]+1160)/50*61)/128]))
                eyes.append(q+[side*3,0,0])
    return skin,eyes,np.array(uv)

pairs={}
for a,b in spec.data['mirror']['bones']:pairs[a]=b;pairs[b]=a
for part in spec.data['part']:
    what=part['what']
    if what=='blaze':continue  # current concept has a chestnut face and brass forehead ornament
    if FID and not FAT and what in ('croup and rump','mane','tail'):
        continue  # Replaced below by continuous shaped profiles, with no buried ellipsoid caps.
    for mirror in ((False,True) if part.get('mirror') else (False,)):
        bone=pairs[part['bone']] if mirror else part['bone']
        pj=joints.copy()
        if mirror:
            for a,b in pairs.items():pj[a]=joints[b]
        def P(v):return rigs._point(v,pj,mirror)
        colour=palette[part['colour']]
        if FID and not FAT and what.startswith('ear ('):
            side=1 if 'right' in what else -1
            emit(bone,loft([[side*55,-1240,-625],[side*75,-1330,-610],[side*95,-1400,-595]],
                          [(24,15),(23,13),(2,2)],[1,0,0],[0,0,1],6),colour)
            continue
        if FID and not FAT and what=='plume':
            emit(bone,loft([[0,-1270,-625],[0,-1370,-610],[0,-1460,-570],[0,-1490,-525]],
                          [(14,17),(44,38),(36,36),(2,2)],[1,0,0],[0,0,1],6),colour)
            continue
        if FID and not FAT and what=='nosebag':
            emit(bone,loft([[0,-1055,120],[0,-1100,120],[0,-1250,110],[0,-1295,100]],
                          [(60,65),(88,78),(95,82),(80,72)],[1,0,0],[0,0,1],8),colour)
            continue
        if FID and not FAT and what=='barrel':
            emit(bone,loft([[0,-790,z] for z in (-460,-320,40,300,430)],
                          [(155,205),(255,305),(280,320),(250,280),(140,170)],
                          [1,0,0],[0,1,0],10),colour)
            continue
        if FID and not FAT and what=='neck':
            emit(bone,loft([[0,-840,-370],[0,-1000,-465],[0,-1150,-570],[0,-1240,-640]],
                          [(160,225),(145,190),(105,140),(70,85)],
                          [1,0,0],[0,0,1],8),colour)
            continue
        if FID and not FAT and what=='harness: girth and back pad':
            # Match the barrel's ten-sided cross-section, with just the visible belt.
            t=loft([[0,-790,-180],[0,-790,-135]],[(270,319),(274,321)],
                   [1,0,0],[0,1,0],10)
            emit(bone,t[:20],colour)
            continue
        if FID and not FAT and what=='collar':
            t=loft([[0,-945,-430],[0,-985,-455]],[(163,218),(155,208)],
                   [1,0,0],[0,0,1],8)
            emit(bone,t[:16],colour)
            continue
        if 'box' in part:
            d=part['box']; rot=d.get('rot',(0,0,0));c=P(d['c']);size=list(d['s'])
            if not FAT:
                if what=='barrel': size=[440,460,740]
                elif what=='croup and rump':size=[410,410,280]
                elif what=='chest':size=[400,410,270]
                elif what=='harness: girth and back pad':size=[455,475,55]
                elif what=='nosebag':c=np.array([0,-1190,120]);size=[190,260,175]
                elif what=='nosebag: gathered top':c=np.array([-10,-1310,80]);size=[175,120,160]
                elif what=='nosebag: feed heap':c=np.array([-10,-1365,80]);size=[110,35,100]
                elif 'hoof' in what or 'feathering' in what:size=[v*1.3 for v in size]
                if 'foreleg' in what:c[0]*=1.35
                if FID:
                    if what=='chest':size=[495,545,330];c[1]=-780
                    elif what=='harness: girth and back pad':size=[565,650,55];c[1]=-790
                    elif 'feathering' in what:size=[v*1.2 for v in size]
                    elif 'hoof' in what:size=[size[0]*1.22,size[1]*1.15,size[2]*1.18]
                    elif 'blinker' in what:c[0]*=1.2;c[2]+=105;size=[10,60,65]
                    elif what=='nosebag: gathered top':c=np.array([0,-1305,100]);size=[170,60,150]
                    elif what=='nosebag: feed heap':c=np.array([0,-1325,100]);size=[125,30,110]
            if FAT and what.startswith('belly'):
                tris=oval(c,size,rot,n=10,rings=6)
            elif FAT and 'sole out' in what:
                tris=tube(c+[0,0,size[2]/2],c-[0,0,size[2]/2],[size[1]*.46,size[1]*.5],size[0]/size[1],8)
            elif 'blinker' in what or 'tug strap' in what:
                tris=rigs.box(c,size,rot)
            elif 'hoof' in what:
                tris=tube(c+[0,-size[1]/2,0],c+[0,size[1]/2,0],[size[2]*.42,size[2]*.5],size[0]/size[2],8)
            else:tris=oval(c,size,rot,n=10 if what=='barrel' else 8,rings=4 if FID else 5)
        elif 'limb' in part:
            d=part['limb'];a=P(d['a']);end=P(d['b']);r=np.array(d['r'],float)
            if not FAT and what in ('neck','head','hind quarter','gaskin'):r*=1.25
            if not FAT and 'foreleg' in what:a[0]*=1.35;end[0]*=1.35;r*=1.15
            if FID and not FAT:
                if what in ('hind quarter','gaskin'):r*=1.35
                elif 'forearm' in what:r*=1.55
                elif 'cannon' in what:r*=1.2
            if FAT and what.startswith('mane'):
                tris=loft([[0,-6650,550],[0,-6100,1050],[0,-4900,1300]],[(180,200),(270,360),(320,380)],[1,0,0],[0,0,1],8)
            elif what=='plume':
                mid=(a+end)/2
                tris=loft([a,mid,end,end+[0,-float(r[1])*.5,0]],[(r[0]*.5,r[0]),(r[1]*.7,r[1]),(r[1]*.45,r[1]*.7),(0,0)],[1,0,0],[0,0,1],8)
            else:tris=tube(a,end,r,d.get('flat',1),6 if 'strap' in what else 8)
        else:raise ValueError(what)
        if FID and not FAT and what=='head':
            skin,eyes,uv=head_with_eyes(tris)
            emit(bone,skin,colour)
            emit(bone,eyes,(255,255,255),uv,'ff7_tex_pal0')
        else:emit(bone,tris,colour)
if FID and not FAT:
    # Broad mane follows the back of the curved neck; a tapered tail keeps the
    # horse silhouette instead of the old straight rod. Each is one closed loft.
    emit(3,loft([[0,-1260,-570],[0,-1150,-390],[0,-1000,-270],[0,-855,-190]],
                [(30,35),(48,65),(53,70),(20,25)],[1,0,0],[0,0,1],6),palette['mane'])
    emit(1,loft([[0,-1000,355],[0,-830,460],[0,-590,485],[0,-345,450]],
                [(55,48),(70,60),(65,50),(23,22)],[1,0,0],[0,0,1],6),palette['mane'])
# Distinct horse muzzle, nostrils, small eyes behind blinkers, forehead brass and harness buckles.
if FAT:
    for side in (-1,1):
        emit(5,oval([side*420,-4870,-2240],[220,140,65],(35,0,side*15),6,3),(24,21,20))
        emit(2,oval([side*815,-5860,-650],[60,170,200],n=6,rings=3),(25,20,16))
        emit(2,oval([side*810,-5640,-520],[100,200,190],n=6,rings=3),palette['brass'])
        emit(1,oval([side*2300,-2550,-300],[100,330,320],n=6,rings=3),palette['brass'])
    emit(2,oval([0,-6580,-850],[250,360,95],(50,0,0),6,4),palette['brass'])
else:
    emit(4,oval([0,-914,-897],[160,120,125],(47,0,0),10),(86,70,55))
    for side in (-1,1):
        emit(4,oval([side*57,-925,-951],[25,17,8],(47,0,side*15),6,3),(24,21,20))
        if not FID:emit(4,oval([side*72,-1140,-735],[10,25,24],(0,0,0),6,3),(28,23,17))
        emit(4,oval([side*68,-1100,-710],[14,24,24],(0,0,0),6,3),palette['brass'])
        emit(1,oval([side*(270 if FID else 224),-830 if FID else -900,-155 if FID else -140],[16,42,37],(0,0,0),6,3),palette['brass'])
    emit(4,oval([0,-1200,-738],[28,46,12],(47,0,0),6,4),palette['brass'])
# No original chocobo/moogle fragments may remain on unmapped parts.
for b in sorted(ref.meshed-used):emit(b,rigs.tetra(joints[b],2),(70,40,22))
out=config.OUT/f'task-T156/models/rusty-{creature}-{args.revision}.glb'
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','rig':rig,'concept':'CA-60-rusty','source':'original rounded horse profiles and tack'}))
print('triangles',sum(len(p.pos) for p in parts),'parts',len(used),'file',out)
