"""Original low-poly Jerry study on the battle starter; source geometry is ours.
This is a production WIP, not a final-art claim. Generated glTF stays on NAS.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'src'))
from fs7 import config, intake

SKIN=(225,163,105); HAIR=(65,36,22); JACKET=(58,47,51); SHIRT=(114,152,190)
JEANS=(121,143,173); WHITE=(239,235,218); DARK=(30,25,27)
parser=argparse.ArgumentParser()
parser.add_argument('--kind', choices=('field','battle'), default='battle')
parser.add_argument('--revision')
parser.add_argument('--instance',help='field variant map template and clips')
parser.add_argument('--native-eyes',action='store_true',help='Retain FIELD.TDB eyes on skull-following panels')
parser.add_argument('--model', choices=('CLOUD','HICLOUD','CLOUD-CLOSEUP','CLOUD-DRESS','CLOUD-SWORD','CLOUD-TRAIN','CLOUD-KID','CLOUD-TEEN','CLOUD-WHEELCHAIR','CLOUD-BIKE'), default='CLOUD')
args=parser.parse_args()
FIELD=args.kind=='field'
HI=args.model=='HICLOUD'
CLOSEUP=args.model in ('CLOUD-CLOSEUP','CLOUD-WHEELCHAIR')
PUFFY=args.model=='CLOUD-DRESS'
BIKE=args.model=='CLOUD-BIKE'
SWORD=args.model in ('CLOUD-SWORD','CLOUD-BIKE')
TRAIN=args.model=='CLOUD-TRAIN'
CHAIR=args.model=='CLOUD-WHEELCHAIR'
TEEN=args.model=='CLOUD-TEEN'
# Both memory variants share the small native rig; TEEN changes age/outfit.
KID=args.model in ('CLOUD-KID','CLOUD-TEEN')
if KID:JACKET=SHIRT
STYLED=CLOSEUP or PUFFY or SWORD or TRAIN or KID or CHAIR
if PUFFY: JEANS=(63,91,126)
revision=args.revision or ('r03' if BIKE else 'r05' if CHAIR else 'r03' if TEEN else 'r06' if KID else 'r03' if PUFFY else 'r08' if CLOSEUP else 'r06' if SWORD else 'r05' if TRAIN else 'r05')
if FIELD and HI: parser.error('HICLOUD is a battle-only model')
if STYLED and not FIELD: parser.error('this is a field-only model')
if args.instance and (args.model not in ('CLOUD-CLOSEUP','CLOUD-DRESS','CLOUD-SWORD','CLOUD-TRAIN','CLOUD-KID','CLOUD-TEEN','CLOUD-WHEELCHAIR','CLOUD-BIKE') or args.instance not in intake.resolve(f'jerry/field/{args.model}').instances):
    parser.error("--instance must be one of this field variant's maps")
target=f'field-{args.instance}' if args.instance else f'jerry/{args.kind}/{args.model}'
ref=intake.load_reference(intake.resolve(target))
export_ref=ref
if args.native_eyes and (not FIELD or 'eye' not in {m.name for m in intake.read_scene(ref.starter).materials}):
    parser.error('This slot has no native field eye material; it needs an explicit face-bank binding')
if (SWORD and not BIKE and ref.target.name!='ANCNT2-01') or (KID and ref.target.name!='NIV_TI3-02'):
    # Some story/debug starters begin in raised or tilted poses.
    # Author in a stable pose, then transfer each part in its own bone frame.
    ref=intake.load_reference(intake.resolve('field-NIV_TI3-02' if KID else 'field-ANCNT2-01'))
    if intake.target_model(ref.target).bones != intake.target_model(export_ref.target).bones:
        raise ValueError('Field counterpart requires the same native skeleton')
roles=intake.ff7_roles(ref)
if BIKE:
    roles={'pelvis':5,'chest':6,'head':7,'upperarm.R':16,'forearm.R':17,'hand.R':18,'upperarm.L':20,'forearm.L':21,'hand.L':13,'thigh.R':23,'shin.R':24,'foot.R':25,'toe.R':25,'thigh.L':27,'shin.L':28,'foot.L':29,'toe.L':29}
if CHAIR:
    roles={'pelvis':1,'chest':2,'head':3,'upperarm.L':6,'forearm.L':7,'hand.L':8,'upperarm.R':11,'forearm.R':12,'hand.R':13,'thigh.L':15,'shin.L':16,'foot.L':17,'toe.L':17,'thigh.R':27,'shin.R':28,'foot.R':29,'toe.R':29}
parts=[]

def mesh(b, verts, faces, colour):
    tri=np.array([[verts[i] for i in f] for f in faces],float)
    tri=tri[np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-10]
    # Flat baked light keeps the untextured PS1 surfaces readable.
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-9)
    light=np.array([.3,.8,.5]); light/=np.linalg.norm(light)
    shade=.78+.22*np.maximum(0,normals@light)
    col=np.repeat((shade[:,None]*colour)[:,None,:],3,axis=1)
    parts.append(intake.Part(b,tri,col,None,'vertex colour' if FIELD else 'ff7_color'))

def rings(b, centers, radii, colour, n=6, axes=None, cap_start=True, keep_rings=False):
    if HI: n=max(n,8)
    if FIELD:
        n=min(n,6 if keep_rings else 4 if axes is None else (8 if (CLOSEUP or TRAIN or KID) and b==roles['head'] else 6))
        if axes is None and len(centers)>2 and not keep_rings:
            centers=[centers[0],centers[-1]]
            radii=[radii[0],radii[-1]]
    centers=np.array(centers,float)
    if axes is None:
        up=centers[-1]-centers[0]; up/=np.linalg.norm(up)
        x=np.cross(up,[0,0,1.]); x/=np.linalg.norm(x)
        z=np.cross(x,up)
    else: x,z=axes
    verts=[c+np.cos(i*2*np.pi/n)*rx*x+np.sin(i*2*np.pi/n)*rz*z for c,(rx,rz) in zip(centers,radii) for i in range(n)]
    faces=[]
    for j in range(len(centers)-1):
        for i in range(n):
            a=j*n+i; d=j*n+(i+1)%n; c=d+n; e=a+n
            faces.extend([(a,e,c),(a,c,d)])
    verts.extend([centers[0],centers[-1]])
    for i in range(n):
        if cap_start: faces.append((len(verts)-2,i,(i+1)%n))
        faces.append((len(verts)-1,(len(centers)-1)*n+(i+1)%n,(len(centers)-1)*n+i))
    mesh(b,verts,faces,colour)

def ellipsoid(b,center,scale,colour,n=8,lat=4,axes=None):
    if HI: n+=2; lat+=1
    if FIELD:
        detail=(CLOSEUP or TRAIN or KID) and b==roles['head']
        n=min(n,8 if detail else 6); lat=min(lat,6 if detail else 4)
    center=np.array(center); axes=np.eye(3) if axes is None else axes
    centers=[]; radii=[]
    for phi in np.linspace(-np.pi/2,np.pi/2,lat):
        centers.append(center+axes[:,1]*np.sin(phi)*scale[1])
        radii.append((np.cos(phi)*scale[0],np.cos(phi)*scale[2]))
    rings(b,centers,radii,colour,n,(axes[:,0],axes[:,2]))

def J(b):
    if BIKE and b==13:return np.array([-.35,1.96,2.18])
    if CHAIR and b==17:
        q=ref.joint(29).copy();q[0]=-q[0];return q
    return ref.joint(b)
for side in ('L','R'):
    for a,z,rad,col in [('upperarm','forearm',.077,JACKET),('forearm','hand',.062,JACKET),('thigh','shin',.105,JEANS),('shin','foot',.088,JEANS)]:
        rad*=.8 if KID else 1.8 if BIKE else 1.3 if FIELD else 1
        if KID and a in ('forearm','shin'):col=(SHIRT if a=='forearm' else JEANS) if TEEN else SKIN
        b=roles[a+'.'+side]; p=J(b); q=J(roles[z+'.'+side]); d=q-p
        if KID and not TEEN and a=='shin':
            rings(b,[p-d*.04,p+d*.62],[(rad*.9,rad),(rad*.84,rad*.86)],SKIN,4)
            rings(b,[p+d*.62,q+d*.04],[(rad*.84,rad*.86),(rad*.8,rad*.82)],WHITE,4)
        elif PUFFY and a=='upperarm':
            rings(b,[p-d*.04,p+d*.45,q+d*.04],[(.10,.12),(.17,.19),(.145,.16)],WHITE,6,cap_start=False,keep_rings=True)
        elif PUFFY and a=='forearm':
            rings(b,[p-d*.04,p+d*.82,q+d*.04],[(.145,.16),(.065,.07),(.075,.08)],WHITE,4,cap_start=True,keep_rings=True)
        else:
            rings(b,[p-d*.04,p+d*.18,p+d*.82,q+d*.04],[(rad*.9,rad),(rad,rad),(rad*.85,rad*.88),(rad*.8,rad*.82)],col,n=3 if PUFFY or SWORD else 4 if KID else 6,cap_start=True,keep_rings=TRAIN)
    b=roles['hand.'+side]
    ellipsoid(b,J(b)+[0,-.035,.018],([.06,.06,.05] if KID else [.09,.09,.07] if FIELD else [.054,.072,.05]),SKIN,4 if STYLED else 6,3)
    if HI:
        for dx in (-.028,-.009,.009,.028):
            ellipsoid(b,J(b)+[dx,-.065,.052],[.012,.029,.015],SKIN,4,3)
        ellipsoid(b,J(b)+[.045,-.025,.035],[.021,.04,.025],SKIN,4,3)
    for role in (('foot',) if FIELD and not TRAIN else ('foot','toe')):
        b=roles[role+'.'+side]
        indices = [b, roles['toe.'+side]] if role == 'foot' and not TRAIN else [b]
        p=ref.tris[np.isin(ref.tri_bone,[29] if CHAIR else indices)].reshape(-1,3)
        if CHAIR and side=='L':p=p.copy();p[:,0]*=-1
        c=(p.min(0)+p.max(0))/2
        dims=(p.max(0)-p.min(0))/2
        if TRAIN and role=="foot": c[1]=.10;dims[1]=.08
        if TRAIN:
            # Independent heel and toe parts keep the native bend; flat soles.
            center=J(b)[0];z0,z1=(-.135,.13) if role=='foot' else (.075,.34)
            widths=(.18,.22) if role=='foot' else (.22,.19)
            tops=(.18,.15) if role=='foot' else (.15,.095)
            def shoe(bottom,heights,colour):
                verts=[]
                for z,w,h in zip((z0,z1),widths,heights):
                    verts.extend([[center+x,y,z] for x,y in [(-w/2,bottom),(w/2,bottom),(w/2,h*.7),(.35*w,h),(-.35*w,h),(-w/2,h*.7)]])
                faces=[]
                for i in range(6):
                    a=i;d=(i+1)%6;faces.extend([(a,d,d+6),(a,d+6,a+6)])
                for i in range(1,5):faces.extend([(0,i+1,i),(6,6+i,7+i)])
                mesh(b,verts,faces,colour)
            shoe(.012,(.04,.04),(185,187,183))
            shoe(.035,tops,WHITE)
            if role=='toe':
                for z in (.12,.17,.22):
                    y=tops[0]+(tops[1]-tops[0])*(z-z0)/(z1-z0)+.003
                    mesh(b,[[center-.06,y,z-.007],[center+.06,y,z-.007],[center+.06,y,z+.007],[center-.06,y,z+.007]],[(0,2,1),(0,3,2)],(250,248,237))
        elif BIKE:
            x=c[0];y0=c[1]-dims[1]*.7;w=dims[0]*.8
            z0=c[2]-dims[2]*.8;z1=c[2]+dims[2]*.9
            v=[[x+dx,y,z] for z,h in ((z0,.18),(z1,.10)) for dx,y in [(-w,y0),(w,y0),(w,y0+h),(-w,y0+h)]]
            f=[(0,3,2),(0,2,1),(4,5,6),(4,6,7)]
            for i in range(4):
                j=(i+1)%4;f.extend([(i,j,j+4),(i,j+4,i+4)])
            mesh(b,v,f,WHITE)
        elif CHAIR:
            x=c[0];y0=c[1]-dims[1];z0=c[2]-dims[2]*.90;z1=c[2]+dims[2]*.86;w=dims[0]*.72
            v=[]
            for z,h in ((z0,.18),(z1,.085)):
                v.extend([[x+dx,y,z] for dx,y in [(-w,y0),(w,y0),(w,y0+h*.65),(.65*w,y0+h),(-.65*w,y0+h),(-w,y0+h*.65)]])
            f=[]
            for i in range(6):
                j=(i+1)%6;f.extend([(i,j,j+6),(i,j+6,i+6)])
            for i in range(1,5):f.extend([(0,i+1,i),(6,6+i,7+i)])
            mesh(b,v,f,WHITE)
        elif KID:
            x=c[0];y0=.015;y1=.12;z0=c[2]-dims[2]*.85;z1=c[2]+dims[2]*.85;w=max(dims[0]*.85,.065)
            v=[[x+dx,y,z] for z in (z0,z1) for dx,y in [(-w,y0),(w,y0),(w,y1*.75),(.65*w,y1),(-.65*w,y1),(-w,y1*.75)]]
            f=[]
            for i in range(6):
                j=(i+1)%6;f.extend([(i,j,j+6),(i,j+6,i+6)])
            for i in range(1,5):f.extend([(0,i+1,i),(6,6+i,7+i)])
            mesh(b,v,f,WHITE)
        else:ellipsoid(b,c,np.maximum(dims,[.07,.04,.065]),WHITE,8,3)
# High waist and sport coat, with deliberate separate shirt and lapels.
b=roles['pelvis']; p=J(b)
rings(b,[p+[0,-.04,0],p+[0,.06,0],p+[0,.12,0]],([( .12,.075),(.13,.08),(.12,.075)] if KID else [(.13,.09),(.145,.095),(.12,.09)]),JEANS,cap_start=not PUFFY,keep_rings=TRAIN)
b=roles['chest']; p=J(b); q=J(roles['head']); d=q-p
if PUFFY:
    # Wide shirt hem, two flared collar points and three overlapping ruffles.
    rings(b,[p-[0,.25,0],p+d*.35,p+d*.96],[(.27,.16),(.25,.16),(.16,.10)],WHITE,4,cap_start=False,keep_rings=True)
    for side in (-1,1):
        v=[p+d*.85+[side*.02,0,.12],p+d*1.35+[side*.23,0,.10],p+d*.98+[side*.145,0,-.06],p+d*.83+[side*.06,0,-.07]]
        faces=[(0,1,2),(0,2,3)]
        if side<0: faces=[tuple(reversed(f)) for f in faces]
        # Both surfaces can be seen when the actor turns or bows.
        mesh(b,v,faces+[(c,z,a) for a,z,c in faces],WHITE)
    for k in range(3):
        c=p+d*(.83-k*.25)+[0,0,.19]
        v=[c+[-.065,0,0],c+[.065,0,0],c+[.09,-.085,.025],c+[0,-.11,.06],c+[-.09,-.085,.025]]
        mesh(b,v,[(0,4,3),(0,3,1),(1,3,2)],WHITE if k%2==0 else (214,207,190))
else:
    rings(b,[p-[0,.035,0],p+d*.12,p+d*.7,p+d*.94],([(.15,.085),(.16,.09),(.23,.09),(.23,.075)] if KID else [(.23 if CLOSEUP else .29,.14),(.25,.13),(.30,.13),(.255 if SWORD or TRAIN else .16,.115 if SWORD or TRAIN else .095)] if FIELD else [(.19,.12),(.17,.11),(.21,.115),(.115,.075)]),JACKET,keep_rings=TRAIN)
    # Shirt inset in front, following chest's broad lean.
    x=np.array([1.,0,0]); front=np.array([0.,0,1.])
    if not KID:mesh(b,[p+d*.12+[-.04,0,.091 if KID else .131],p+d*.12+[.04,0,.091 if KID else .131],p+d*.91+[.065,0,.077 if KID else .108],p+d*.91+[-.065,0,.077 if KID else .108]],[(0,1,2),(0,2,3)],SHIRT)
    for s in (-1,1):
        mesh(b,[p+d*.92+[s*.065,0,.08 if KID else .12],p+d*(.72 if TEEN else .45)+[s*.035,0,.087 if TEEN else .09 if KID else .14],p+d*(.85 if TEEN else .7)+[s*(.10 if TEEN else .115),0,.08 if KID else .132]],[(0,1,2) if s==1 else (2,1,0)],(150,177,207) if KID else (81,69,75))
if TEEN:
    for t in (.35,.62):
        c=p+d*t+np.array([0,0,.085-.01*t])
        mesh(b,[c+[-.007,-.008,0],c+[.007,-.008,0],c+[.007,.008,0],c+[-.007,.008,0]],[(0,1,2),(0,2,3)],WHITE)
    b=roles['pelvis'];p=J(b)
    rings(b,[p+[0,.065,0],p+[0,.085,0]],[(.123,.078),(.123,.078)],DARK,4,cap_start=False)
    mesh(b,[p+[-.014,.065,.080],p+[.014,.065,.080],p+[.014,.086,.080],p+[-.014,.086,.080]],[(0,1,2),(0,2,3)],(174,157,111))
# Head coordinate frame: artist X, up, face direction, derived only from skeleton.
b=roles['head']; M=ref.bones[b]; axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
origin=J(b)
HEAD_SCALE=1.65 if TRAIN else 1.95 if FIELD else 1.15
def H(p): return origin+axes@(np.array(p)*HEAD_SCALE)
def ball(p,scale,col,n=8,lat=4): ellipsoid(b,H(p),np.array(scale)*HEAD_SCALE,col,n,lat,axes)
# Long oval skull, cheek and chin; compact swept-back hair, large nose and ears.
ball([0,.17,.025],([.145,.175,.12] if TEEN else [.16,.16,.125] if KID else [.13,.184,.11]),SKIN,8 if TEEN else 6 if TRAIN or KID else 10,5 if CLOSEUP or TRAIN or KID else 6)
# Keep the eye surfaces close to the actual low-poly skull, not a floating plane.
skull=parts[-1].pos.copy();skull_part=parts[-1]
def eye_point(p, offset):
    if not (SWORD or TRAIN or KID or CHAIR):return H(p)
    local=(skull-origin)@axes/HEAD_SCALE
    x,y,_=p;zs=[]
    for tri in local:
        mat=np.column_stack([tri[1,:2]-tri[0,:2],tri[2,:2]-tri[0,:2]])
        if abs(np.linalg.det(mat))<1e-10:continue
        u,v=np.linalg.solve(mat,np.array([x,y])-tri[0,:2])
        if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:
            zs.append(tri[0,2]+u*(tri[1,2]-tri[0,2])+v*(tri[2,2]-tri[0,2]))
    if not zs:raise ValueError('Eye point is outside the skull')
    return H([x,y,max(zs)+offset])
if KID or CHAIR or BIKE:
    # Open neck sleeve overlaps the shirt and skull; its ends stay internal.
    v=[H([x,y,z]) for y in (-.025,.06) for x,z in [(-.045,-.025),(.045,-.025),(.045,.055),(-.045,.055)]]
    faces=[]
    for i in range(4):
        j=(i+1)%4;faces.extend([(i,i+4,j+4),(i,j+4,j)])
    mesh(b,v,faces,SKIN)
if not KID:ball([0,.065,.065],[.085,.058,.075],SKIN,4 if STYLED else 8,3)
for s in (-1,1): ball([s*(.136 if TEEN else .15 if KID else .123),.16,.012],[.028,.043,.023],SKIN,4 if STYLED else 6,3)
ball([0,.177,.129],([.035,.045,.035] if TEEN else [.035,.035,.035] if KID else [.035,.066,.045]),SKIN,8 if CLOSEUP else 6,4)
if not KID and not BIKE:ball([0,.149,.157],[.037,.025,.026],SKIN,6,3)
hair_start=len(parts)
ball([0,.277,-.018],([.145,.085,.12] if TEEN else [.16,.085,.125] if KID else [.126,.085,.099]),HAIR,6 if TRAIN or KID else 10,4)
if FIELD:
    if KID:
        ball([-.012,.335 if TEEN else .325,.025],[.14 if TEEN else .15,.055,.10],HAIR,6,4)
    elif TRAIN:
        ball([-.012,.33,.025],[.12,.060,.08],HAIR,6,4)
    elif CHAIR:
        ball([-.012,.33,.025],[.12,.060,.08],HAIR,6,4)
    elif CLOSEUP:
        for c in [[-.05,.34,.03],[.05,.35,.01]]:
            ball(c,[.075,.055,.07],HAIR,6,4)
    else:
        ball([0,.325,.025],([.14,.065,.10] if KID else [.115,.065,.085]),HAIR,6,4)
    for side in (-1,1): ball([side*(.127 if TEEN else .14 if KID else .112),.227,-.008],[.027,.07,.06],HAIR,4,3)
else:
    for p,sc in [([-.079,.315,.037],[.055,.048,.055]),([-.025,.344,.037],[.058,.045,.057]),([.039,.346,.026],[.062,.045,.059]),([.089,.315,.008],[.045,.047,.06]),([-.112,.227,-.008],[.027,.07,.06]),([.112,.232,-.01],[.025,.067,.06])]: ball(p,sc,HAIR,7,3)
if BIKE:
    for part,wind_bone in zip(parts[hair_start:],(8,9,10,12)):
        part.bone=wind_bone
    # Conceal the unused fifth original hair part inside the skull.
    c=H([0,.22,0]);r=.002
    mesh(14,[c+[r,r,r],c+[r,-r,-r],c+[-r,r,-r],c+[-r,-r,r]],[(0,2,1),(0,1,3),(0,3,2),(1,2,3)],HAIR)
def face_oval(p,rx,ry,colour,n=8):
    if FIELD: n=min(n,6 if tuple(colour)==WHITE else 4)
    if HI: p=np.array(p)+[0,0,.025]
    offset=.004 if tuple(colour)==WHITE else .007
    verts=[eye_point(p,offset)]+[eye_point(np.array(p)+[rx*np.cos(t),ry*np.sin(t),0],offset) for t in np.linspace(0,2*np.pi,n,endpoint=False)]
    mesh(b,verts,[(0,i+1,(i+1)%n+1) for i in range(n)],colour)
# Native eye surfaces need both UVs and explicit head geometry.
for s in (-1,1):
    if args.native_eyes:
        from native_face_panels import eye_panel
        parts.append(eye_panel(skull_part,origin,axes,HEAD_SCALE,
                               (s*.049-.028,.199,s*.049+.028,.239),mirror=s<0,
                               uv_rect=(4/32+(s>0),16/32,27/32+(s>0),29/32)))
    else:
        face_oval([s*.049,.218,.14 if STYLED else .126],.023 if STYLED else .026,.014 if SWORD or TRAIN else .021 if KID else .023 if STYLED else .031,WHITE)
        face_oval([s*.044,.216,.142 if STYLED else .128],.007 if SWORD or TRAIN else .009,.009 if SWORD or TRAIN else .015 if STYLED else .017,DARK,6)
    v=[H([s*.021,.261,.145 if HI or STYLED else .12]),H([s*.079,.269,.125 if HI or STYLED else .1]),H([s*.078,.279,.125 if HI or STYLED else .1]),H([s*.021,.273,.145 if HI or STYLED else .12])]
    if TRAIN or KID or CHAIR or BIKE:
        v=[eye_point([x,y,0],.006) for x,y in [(s*.021,.255),(s*.079,.261),(s*.078,.271),(s*.021,.267)]]
    mesh(b,v,[(0,1,2),(0,2,3)] if s==-1 else [(2,1,0),(3,2,0)],HAIR)
# Neutral asymmetric mouth, not a permanent wide grin.
mouth_z=.147 if STYLED else .12
mouth=[[-.045,.099,mouth_z],[.043,.104,mouth_z],[.039,.095,mouth_z+.003],[-.038,.091,mouth_z+.003]]
mesh(b,[eye_point(p,.007) if TRAIN or KID or CHAIR or BIKE else H(p) for p in mouth],[(0,2,1),(0,3,2)],(116,63,46))
if CLOSEUP or TRAIN:
    # Belt and small brass buckle remain legible at the close-up map scale.
    b=roles['pelvis'];p=J(b)
    mesh(b,[p+[-.135,.085,.099],p+[.135,.085,.099],p+[.135,.06,.103],p+[-.135,.06,.103]],[(0,2,1),(0,3,2)],DARK)
    mesh(b,[p+[-.018,.087,.104],p+[.018,.087,.104],p+[.018,.058,.108],p+[-.018,.058,.108]],[(0,2,1),(0,3,2)],(184,149,84))
# Field microphone: heavy base toward the original blade tip.
if SWORD:
    b=roles['hand.R'];M=ref.bones[b]
    def Q(v):return J(b)+M[:3,:3]@(np.array(v)*(1.6 if BIKE else 1))
    def prop(ys,rs,col,n=4,cap_start=True):
        rings(b,[Q([0,y,0]) for y in ys],[(r,r) for r in rs],col,n,axes=(M[:3,0],M[:3,2]),keep_rings=True,cap_start=cap_start)
    prop([-.17,1.45],[.024,.024],(180,190,204),cap_start=False)
    prop([1.40,1.50],[.08,.20],(130,143,160),n=6)
    prop([-.31,-.26,-.16],[.05,.08,.06],(195,204,212))
    rings(b,[Q([-.16,-.10,0]),Q([.16,-.10,0])],[(.022,.022),(.022,.022)],(189,199,208),4)
if CHAIR:
    # The left foot shares its native shin part; right foot has its own part.
    for part in parts:
        if part.bone==17:part.bone=16
    from jerry_chair import append_geometry
    append_geometry(mesh, J)
if BIKE:
    for part in parts:
        if part.bone==13:part.bone=21
if export_ref is not ref:
    for part in parts:
        move=export_ref.bones[part.bone]@np.linalg.inv(ref.bones[part.bone])
        part.pos=part.pos@move[:3,:3].T+move[:3,3]
    ref=export_ref
instance_suffix='-'+args.instance if args.instance else ''
out=config.OUT/f'task-T156/models/jerry-{args.kind}-{args.model}{instance_suffix}-{revision}.glb'
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','source':'original procedural profile geometry','concept':'CA-10-jerry-teen' if TEEN else 'CA-10-jerry-child' if KID else 'CA-10-jerry-puffy-shirt' if PUFFY else 'CA-10-jerry'}))
print('triangles',sum(len(p.pos) for p in parts),'file',out)
