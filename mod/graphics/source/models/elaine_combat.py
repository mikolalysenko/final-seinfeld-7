"""Original tailored Elaine combat geometry on the unmodified TIFA rig.

Native texture atlas, animation sections and all purse weapons come from --source.
The skirt has overlapping articulated wrap panels; the head uses original eye
pixels on cut skin surfaces. Lighting is baked once; matching corners are welded.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake, templates
from native_face_panels import eye_panel
from npc_native_faces import conform_edges
from surface_finish import corner_normals, finish
from jerry_combat_shared import paint as _paint

SKIN=np.array([238,181,141.]); HAIR=np.array([79,43,28.])
BLAZER=np.array([51,43,48.]); LAPEL=np.array([72,57,58.]); CREAM=np.array([234,219,184.])
SKIRT=np.array([135,58,41.]); FLOWER=np.array([217,178,105.]); GOLD=np.array([201,150,66.])
TIGHTS=np.array([55,42,40.]); BOOT=np.array([46,35,31.]); LIP=np.array([150,65,54.])


def paint(part,outline,colour):
    """Split only triangles near the painted region, then conform shared edges."""
    xy=np.asarray(outline,float);lo,hi=xy.min(0),xy.max(0)
    hit=np.all(part.pos[:,:,:2].max(1)>=lo,axis=1)&np.all(part.pos[:,:,:2].min(1)<=hi,axis=1)
    if not hit.any():return
    local=intake.Part(part.bone,part.pos[hit].copy(),part.col[hit].copy(),None,part.material)
    _paint(local,outline,colour)
    part.pos=np.concatenate([part.pos[~hit],local.pos]);part.col=np.concatenate([part.col[~hit],local.col])


def mesh(bone,vertices,faces,colour,parts):
    pos=np.asarray(vertices,float)[np.asarray(faces,int)]
    keep=np.linalg.norm(np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0]),axis=1)>1e-10
    pos=pos[keep]
    part=intake.Part(bone,pos,np.broadcast_to(colour,pos.shape).copy(),None,'ff7_color')
    parts.append(part)
    return part


def ring_mesh(bone,rings,colour,parts,caps=True):
    n=len(rings[0]);v=np.concatenate(rings);f=[]
    for j in range(len(rings)-1):
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n
            f.extend([(a,b,b+n),(a,b+n,a+n)])
    if caps:
        for i in range(1,n-1):
            f.extend([(0,i+1,i),((len(rings)-1)*n,(len(rings)-1)*n+i,(len(rings)-1)*n+i+1)])
    p=mesh(bone,v,f,colour,parts)
    # Rings may run either direction. Orient their closed surface consistently.
    t=p.pos;volume=np.sum(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])))/6
    if volume<0:p.pos=p.pos[:,[0,2,1]]
    return p


def loft(bone,centres,radii,colour,parts,n=8,axes=None,caps=True):
    cs=np.asarray(centres,float)
    if axes is None:
        d=cs[-1]-cs[0];d/=np.linalg.norm(d)
        u=np.cross(d,[0,0,1.])
        if np.linalg.norm(u)<.01:u=np.cross(d,[0,1.,0])
        u/=np.linalg.norm(u);v=np.cross(d,u)
    else:u,v=axes
    rings=[c+np.cos(np.arange(n)*2*np.pi/n)[:,None]*rx*u+np.sin(np.arange(n)*2*np.pi/n)[:,None]*rz*v for c,(rx,rz) in zip(cs,radii)]
    return ring_mesh(bone,rings,colour,parts,caps)


def ball(bone,centre,radii,colour,parts,n=8):
    c=np.asarray(centre);rx,ry,rz=radii
    levels=[(-.95,.31),(-.5,.866),(.5,.866),(.95,.31)]
    return loft(bone,[c+[0,ry*y,0]for y,r in levels],[(rx*r,rz*r)for y,r in levels],colour,parts,n,(np.array([1,0,0]),np.array([0,0,1])))


def transform(part,origin,axes):
    part.pos=part.pos@axes.T+origin
    return part


def head(ref,parts):
    bone=2;M=ref.bones[bone];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=ref.joint(bone)
    local=[]
    neck=loft(bone,[[0,-.035,0],[0,.045,.008]],[(.044,.044),(.049,.048)],SKIN,local,8,([1,0,0],[0,0,1]))
    rings=[(.018,.048,.057),(.055,.078,.08),(.12,.105,.099),(.18,.108,.10),(.235,.095,.087),(.27,.060,.057)]
    skull=loft(bone,[[0,y,.018]for y,x,z in rings],[(x,z)for y,x,z in rings],SKIN,local,10,([1,0,0],[0,0,1]))
    skull.col[skull.pos.mean(1)[:,2]<.008]=HAIR
    # Smile and teeth are colour regions of the skin surface, with no floating planes.
    paint(skull,[(-.040,.078),(.043,.082),(.029,.060),(-.026,.057)],LIP)
    paint(skull,[(-.029,.075),(.032,.078),(.025,.068),(-.022,.065)],CREAM)
    eyes=[]
    for sign in [-1,1]:
        x0,x1=sorted([sign*.020,sign*.082])
        e=eye_panel(skull,np.zeros(3),np.eye(3),1,(x0,.137,x1,.179),uv_rect=(12/176,30/64,53/176,57/64),mirror=sign>0,offset=.006,front_z=.04)
        e.material='ff7_tex_pal0';eyes.append(e)
        # Small ears, open gold hoops and a slim angular nose, all in the head frame.
        ball(bone,[sign*.108,.124,.006],[.017,.029,.022],SKIN,local,6)
        n=8;ctr=np.array([sign*.121,.072,.084]);v=[ctr+[np.cos(a)*r,np.sin(a)*r,0]for r in [.025,.017]for a in np.arange(n)*2*np.pi/n]
        f=[(i,(i+1)%n,(i+1)%n+n)for i in range(n)]+[(i,(i+1)%n+n,i+n)for i in range(n)]
        p=mesh(bone,v,f,GOLD,local);p.col=np.broadcast_to(GOLD,p.pos.shape).copy()
    mesh(bone,[[-.015,.143,.113],[.015,.143,.113],[0,.106,.133],[-.020,.108,.112],[.020,.108,.112]],[(0,2,1),(0,3,2),(1,2,4),(2,3,4)],SKIN,local)
    conform_edges(skull)
    # Hand-shaped overlapping curl locks. Fully buried faces are discarded.
    specs=[([-.115,.268,.015],[.078,.080,.090]),([-.025,.306,.010],[.080,.078,.095]),
           ([.070,.285,.008],[.082,.079,.095]),([.145,.225,-.015],[.080,.090,.10]),
           ([-.170,.190,-.025],[.075,.085,.100]),([-.18,.095,-.055],[.077,.088,.105]),
           ([-.135,.015,-.095],[.085,.085,.105]),([.185,.128,-.045],[.077,.085,.105]),
           ([.17,.035,-.085],[.080,.090,.105]),([.09,-.045,-.12],[.095,.085,.100]),
           ([0,.20,-.125],[.125,.100,.095]),([-.045,.075,-.135],[.120,.105,.10])]
    # Skin and ears entirely buried inside a lock never reach the screen.
    for p in local:
        keep=np.ones(len(p.pos),bool)
        for c,r in specs:
            dist=np.sum(((p.pos-np.asarray(c))/np.asarray(r))**2,axis=2)
            keep &= ~np.all(dist<.65,axis=1)
        p.pos,p.col=p.pos[keep],p.col[keep]
    curls=[]
    for i,(centre,radii) in enumerate(specs):
        c=np.asarray(centre);rx,ry,rz=radii;levels=[(-.95,.31),(-.25,.97),(.6,.80),(.95,.31)]
        p=loft(bone,[c+[0,ry*y,0]for y,r in levels],[(rx*r,rz*r)for y,r in levels],HAIR*(.94+.02*(i%4)),curls,6,([1,0,0],[0,0,1]))
    for i,p in enumerate(curls):
        keep=np.ones(len(p.pos),bool)
        for j,(c,r) in enumerate(specs):
            if i==j:continue
            dist=np.sum(((p.pos-np.asarray(c))/np.asarray(r))**2,axis=2)
            keep &= ~np.all(dist<.80,axis=1)
        p.pos,p.col=p.pos[keep],p.col[keep];local.append(p)
    for p in local+eyes:parts.append(transform(p,origin,axes))


def skirt_cell(bone,quad,flower,parts):
    # Bilinear patch with a flower cut into the surface. No decal overdraw.
    q=np.asarray(quad)
    def P(uv):
        u,v=uv;return (1-u)*(1-v)*q[0]+u*(1-v)*q[1]+u*v*q[2]+(1-u)*v*q[3]
    if not flower:
        return mesh(bone,q,[(0,1,2),(0,2,3)],SKIRT,parts)
    star=[];outer=[]
    for i in range(10):
        a=2*np.pi*i/10+np.pi/2;d=np.array([np.cos(a),np.sin(a)])
        star.append(np.array([.5,.5])+d*(.30 if i%2==0 else .14))
        outer.append(np.array([.5,.5])+d*.5/max(abs(d)))
    # Include the cell's four corners in the boundary, preserving adjacent seams.
    boundary=sorted(outer+list(np.array([[0,0],[1,0],[1,1],[0,1]])),key=lambda v:np.arctan2(v[1]-.5,v[0]-.5))
    vertices=[];cols=[]
    for i in range(10):
        a,b=star[i],star[(i+1)%10];oa,ob=outer[i],outer[(i+1)%10]
        # The short perimeter arc between each pair may contain a square corner.
        angle=lambda v:(np.arctan2(v[1]-.5,v[0]-.5)%(2*np.pi))
        aa,bb=angle(oa),angle(ob);span=(bb-aa)%(2*np.pi)
        arc=[v for v in boundary if 1e-8<(angle(v)-aa)%(2*np.pi)<span-1e-8]
        arc.sort(key=lambda v:(angle(v)-aa)%(2*np.pi))
        poly=[a,oa]+arc+[ob,b]
        for k in range(1,len(poly)-1):vertices.append([P(poly[0]),P(poly[k]),P(poly[k+1])]);cols.append(SKIRT)
        vertices.append([P([.5,.5]),P(a),P(b)]);cols.append(FLOWER*(.95 if i%2 else 1.))
    p=intake.Part(bone,np.array(vertices),np.repeat(np.array(cols)[:,None,:],3,axis=1),None,'ff7_color');parts.append(p);return p


def build(source,out):
    doc,_=templates._read_glb(Path(source))
    if doc.get('extras',{}).get('fs7',{}).get('model') != 'TIFA':
        raise ValueError('The source must be an exported TIFA battle model')
    ref=intake.load_reference(intake.resolve('battle-TIFA'));J=ref.joint;parts=[]
    # Author the blazer in the chest's frame, so shoulders and waist follow the native joints.
    M=ref.bones[1];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    torso=[]
    p=loft(1,[[0,-.16,.0],[0,-.035,.0],[0,.135,0],[0,.22,0]],[(.175,.111),(.130,.092),(.176,.115),(.106,.080)],BLAZER,torso,8,([1,0,0],[0,0,1]))
    paint(p,[(-.070,.24),(.070,.24),(0,.015)],CREAM)
    for sign in [-1,1]:
        poly=[(sign*.067,.23),(sign*.107,.16),(sign*.045,.04),(sign*.022,.07)]
        paint(p,poly,LAPEL)
    conform_edges(p)
    parts.extend(transform(p,J(1),axes)for p in torso)
    # Fitted sleeves have volume around elbows; hands and boots stay at the native pivots.
    for upper,fore,hand in [(26,27,28),(31,32,None)]:
        shoulder,elbow=J(upper),J(fore)
        if hand is not None:wrist=J(hand)
        else:
            d,b=templates._read_glb(Path(source));wrist=np.array(next(n for n in d['nodes']if n.get('name')=='weapon00')['translation'])
        for bone,a,b,ra,rb in [(upper,shoulder,elbow,.074,.064),(fore,elbow,wrist,.065,.052)]:
            d=b-a;p=loft(bone,[a-d*.07,a+d*.55,b+d*.04],[(ra,ra*.9),(ra*.98,ra*.88),(rb,rb*.88)],BLAZER,parts,6)
        if hand is not None:
            d=wrist-elbow;d/=np.linalg.norm(d)
            ball(hand,wrist+d*.044,[.052,.066,.051],SKIN,parts,6)
    for hip,thigh,shin,foot,toe in [(11,12,13,15,16),(18,19,20,22,23)]:
        for bone,a,b,ra,rb in [(hip,J(hip),J(thigh),.075,.074),(thigh,J(thigh),J(shin),.063,.047),(shin,J(shin),J(foot),.053,.040)]:
            d=b-a;loft(bone,[a-d*.10,b-d*(.11 if bone==shin else -.04)],[(ra,ra),(rb,rb)],TIGHTS,parts,6)
        # The boots are authored in each native foot frame, with an articulated toe.
        for bone,length,width in [(foot,.13,.065),(toe,.09,.069)]:
            ax=ref.bones[bone][:3,:3];bootparts=[]
            ring=[]
            for z,y,w in [(-.04,.016,width*.8),(.0,.10,width), (length,.072,width*.95)]:
                ring.append(np.array([[-w,.014,z],[-w,y*.82,z],[-w*.65,y,z],[w*.65,y,z],[w,y*.82,z],[w,.014,z]]))
            p=ring_mesh(bone,ring,BOOT,bootparts)
            p.col[p.pos.mean(1)[:,1]<.025]*=.65
            parts.extend(transform(p,J(bone),ax)for p in bootparts)
    # Native stance has staggered legs; close the skirt around their actual positions.
    side=J(11)-J(18);side[1]=0;side/=np.linalg.norm(side);front=np.cross(side,[0,1,0]);up=np.array([0,1.,0])
    waist=J(9)+[0,-.04,0];hips=(J(12)+J(19))/2+[0,.09,0];hem=(J(13)+J(20))/2+[0,-.045,0]
    loft(9,[waist,hips+[0,-.13,0]],[(.150,.120),(.220,.180)],SKIRT,parts,12,(side,front))
    # A pair of half wraps overlaps at the front/back seam; each opens with its thigh.
    for bone,sign in [(12,1),(19,-1)]:
        angles=np.linspace(-np.pi/2-.16,np.pi/2+.16,7)
        rings=[]
        for t in [0,.5,1.]:
            c=hips+(hem-hips)*t;rx=.19+.075*t;rz=.155+.060*t
            rings.append([c+side*(sign*np.cos(a)*rx)+front*(np.sin(a)*rz)for a in angles])
        for j in range(2):
            for i in range(6):
                quad=[rings[j][i],rings[j][i+1],rings[j+1][i+1],rings[j+1][i]]
                if sign<0:quad=quad[::-1]
                p=skirt_cell(bone,quad,(j==0 and i in [1,4])or(j==1 and i in [3]),parts)
                # Reverse if needed to ensure the panel faces out from the body.
                norm=np.cross(p.pos[:,1]-p.pos[:,0],p.pos[:,2]-p.pos[:,0]);ctr=p.pos.mean(1);radial=ctr-(hips+hem)/2;radial[:,1]=0
                flip=np.einsum('ij,ij->i',norm,radial)<0;p.pos[flip]=p.pos[flip][:,[0,2,1]]
    head(ref,parts)
    parts=intake.hide_unused(ref,parts)
    # Weld seams created by the flowers before computing smooth baked normals.
    for bone in sorted({p.bone for p in parts}):
        ps=[p for p in parts if p.bone==bone and p.uv is None]
        if not ps:continue
        joined=intake.Part(bone,np.concatenate([p.pos for p in ps]),np.concatenate([p.col for p in ps]),None,'ff7_color')
        conform_edges(joined)
        parts=[p for p in parts if not(p.bone==bone and p.uv is None)]+[joined]
        n=corner_normals(joined.pos.reshape(-1,3)).reshape(-1,3,3);light=intake.LIGHT/np.linalg.norm(intake.LIGHT)
        joined.col*= (.64+.36*np.maximum(0,n@light))[:,:,None]
    ref.starter=Path(source);raw=Path(out).with_suffix('.raw.glb')
    intake.write_gltf(ref,parts,raw,None,{'author':'codex-models','concept':'CA-12-elaine','recipe':'mod/graphics/source/models/elaine_combat.py','source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),'status':'WIP'})
    doc,blob=templates._read_glb(raw);doc['extras']['fs7_kit']={'lit':True};templates._write_glb(raw,doc,blob)
    result=finish(raw,Path(out));raw.unlink();return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();print(build(args.source,args.out))
