"""George's shared combat parka, compact shoes and native eyes in open wire glasses.

Use a frozen shortened George source for each of the four BARRETT variants.
Each source retains its own animations, native TIM and sixteen installed props.
Body colours receive one lighting bake; matching attribute corners are welded.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake,templates
from elaine_combat import loft,ball,mesh,ring_mesh,transform,paint,conform_edges,corner_normals,finish
from native_face_panels import eye_panel


def facial_wedge(bone, centre, radii, colour, parts):
    """Eight facial planes; a nose or ear needs no hidden sphere rings."""
    c = np.asarray(centre); r = np.diag(radii)
    v = np.concatenate([c+r,c-r])
    return mesh(bone,v,[(0,1,2),(1,3,2),(3,4,2),(4,0,2),
                       (1,0,5),(3,1,5),(4,3,5),(0,4,5)],colour,parts)


def parka(parts, colour, navy, shirt):
    """Closed coat with shirt/zipper columns, without repeated stencil cuts."""
    profile = [(1,0),(.866,.5),(.5,.866),(.30,.9196),(.016,.995712),
               (-.016,.995712),(-.30,.9196),(-.5,.866),(-.866,.5),
               (-1,0),(-.866,-.5),(-.5,-.866),(0,-1),(.5,-.866),(.866,-.5)]
    specs = [(-.18,.27,.18),(-.13,.29,.20),
             (.13,.295,.19),(.20,.27,.18),(.28,.26,.165),(.36,.18,.12)]
    rings = [np.array([[x*rx,y,.02+z*rz] for x,z in profile]) for y,rx,rz in specs]
    p = ring_mesh(2,rings,colour,parts)
    # Every column shares its positions with the next: the neckline and hem
    # remain capped even where cloth colours change.
    centre = p.pos.mean(1)
    width = np.interp(centre[:,1], [r[0] for r in specs], [r[1] for r in specs])
    p.col[p.pos[:,:,1].min(1)>=.20-1e-8] = navy
    front = centre[:,2]>.02
    panel = front & (abs(centre[:,0]) < width*.30-1e-7)
    p.col[panel] = shirt
    zipper = front & (abs(centre[:,0]) < width*.016-1e-7)
    p.col[zipper] = [105,101,72]
    # Paint the padded folds on existing rings, including the shaded hem.
    y = p.pos[:,:,1]
    factor = 1-.18*np.exp(-((y+.13)/.035)**2)-.15*np.exp(-((y-.13)/.04)**2)
    p.col *= factor[:,:,None]
    return p


def head(ref,parts):
 bone=3;M=ref.bones[bone];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=ref.joint(bone)+axes@np.array([0,-.055,0]);local=[]
 SKIN=np.array([238,182,140.]);HAIR=np.array([62,40,28.]);RIMS=np.array([117,87,41.])
 loft(bone,[[0,-.035,0],[0,.07,.01]],[(.065,.062),(.073,.065)],SKIN,local,8,([1,0,0],[0,0,1]))
 rings=[(.035,.074,.070),(.075,.111,.098),(.12,.137,.112),(.17,.143,.118),(.22,.132,.111),(.268,.103,.091),(.299,.058,.054)]
 skull=loft(bone,[[0,y,.015]for y,x,z in rings],[(x,z)for y,x,z in rings],SKIN,local,12,([1,0,0],[0,0,1]))
 # The fringe is part of the scalp surface: no overlapping hair shell to flicker.
 ctr=skull.pos.mean(1);mask=(skull.pos[:,:,1].min(1)>=.12-1e-8)&(skull.pos[:,:,1].max(1)<=.22+1e-8)&(ctr[:,2]<.005);skull.col[mask]=HAIR
 paint(skull,[(-.039,.088),(0,.091),(.039,.087),(.025,.080),(-.026,.081)],[135,70,51])
 eyes=[]
 for sign in [-1,1]:
  x0,x1=sorted([sign*.031,sign*.101]);e=eye_panel(skull,np.zeros(3),np.eye(3),1,(x0,.151,x1,.193),uv_rect=(18/220,31/128,49/220,45/128),mirror=sign>0,offset=.005,front_z=.05);e.material='ff7_tex_pal0';eyes.append(e)
  facial_wedge(bone,[sign*.142,.148,.006],[.021,.035,.028],SKIN,local)
 # Rounded angular nose, distinct from the eye panels.
 facial_wedge(bone,[0,.150,.143],[.031,.027,.024],SKIN,local)
 def project(points,lift):
  out=np.asarray(points,float).copy()
  for p in out:
   hits=[]
   for tri in skull.pos:
    a=np.column_stack([tri[1,:2]-tri[0,:2],tri[2,:2]-tri[0,:2]])
    if abs(np.linalg.det(a))<1e-10:continue
    u,v=np.linalg.solve(a,p[:2]-tri[0,:2])
    if min(u,v)>=-1e-7 and u+v<=1+1e-7:hits.append(tri[0,2]+u*(tri[1,2]-tri[0,2])+v*(tri[2,2]-tri[0,2]))
   if not hits:raise ValueError('Wire rim outside cheek')
   p[2]=max(hits)+lift
  return out
 for sign in [-1,1]:
  center=sign*.066;n=10;a=np.arange(n)*2*np.pi/n
  v=np.concatenate([np.column_stack([center+np.cos(a)*rx,.172+np.sin(a)*ry,np.zeros(n)])for rx,ry in [(.050,.037),(.045,.032)]])
  v=project(v,.013);f=[]
  for i in range(n):j=(i+1)%n;f.extend([(i,j,j+n),(i,j+n,i+n)])
  mesh(bone,v,f,RIMS,local)
  outer=project([[sign*.115,.174,0]],.013)[0];rear=np.array([sign*.146,.162,.012]);up=np.array([0,.003,0])
  mesh(bone,[outer-up,outer+up,rear+up,rear-up],[(0,1,2),(0,2,3),(2,1,0),(3,2,0)],RIMS,local)
  # Brows live above the lenses instead of covering the eyes.
  paint(skull,[(sign*.023,.231),(sign*.099,.217),(sign*.099,.224),(sign*.023,.238)],HAIR)
 bridge=project([[-.017,.175,0],[.017,.175,0],[.017,.180,0],[-.017,.180,0]],.014);mesh(bone,bridge,[(0,1,2),(0,2,3)],RIMS,local)
 conform_edges(skull)
 for p in local+eyes:parts.append(transform(p,origin,axes))


def build(source,out):
    source=Path(source);out=Path(out)
    doc,_=templates._read_glb(source);name=doc.get('extras',{}).get('fs7',{}).get('model')
    if name not in ('BARRETT','BARRETT2','BARRETT3','BARRETT4'):raise ValueError('Expected a shortened George combat source')
    ref=intake.load_reference(intake.resolve('battle-'+name));scene=intake.read_scene(source)
    oldjoint=ref.joint(12).copy();doc,_=templates._read_glb(source);weapon=np.array(next(n for n in doc['nodes']if n.get('name')=='weapon00')['translation'])
    lengths,_,_=intake.input_lengths(scene,ref);intake.reproportion(ref,lengths);J=ref.joint;rightwrist=weapon-oldjoint+J(12);parts=[]
    TAN=np.array([199,152,94.]);NAVY=np.array([49,59,91.]);SHIRT=np.array([147,72,49.]);PANTS=np.array([171,148,108.]);SKIN=np.array([238,182,140.])
    local=[];M=ref.bones[2];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    parka(local,TAN,NAVY,SHIRT)
    parts.extend(transform(p,J(2),ax)for p in local)
    # The down hood forms an open horseshoe around the back of the collar.
    local=[]
    rings=[]
    for a in np.linspace(0,np.pi,5):
     c=np.array([.17*np.cos(a),.365-.025*np.sin(a),-.095-.095*np.sin(a)]);outward=np.array([np.cos(a),0,-np.sin(a)]);up=np.array([0,1.,0]);rings.append([c+.043*(np.cos(t)*outward+np.sin(t)*up)for t in np.arange(4)*2*np.pi/4])
    ring_mesh(2,rings,TAN*.86,local)
    parts.extend(transform(p,J(2),ax)for p in local)
    for a,b,c,d in [(5,6,7,J(8)),(10,11,12,rightwrist)]:
     for bone,start,end,ra,rb,color in [(a,J(a),J(b),.13,.135,NAVY),(b,J(b),J(c),.135,.12,TAN),(c,J(c),d,.122,.09,TAN)]:
      delta=end-start;p=loft(bone,[start+delta*(.40 if bone==a else -.12),start+delta*.50,end+delta*.06],[(ra*.94,ra*.94),(ra,ra),(rb,rb)],color,parts,6)
      if bone==b:p.col[((p.pos.mean(1)-start)@delta)/(delta@delta)<.49]=NAVY
     ball(a,J(b),[.131,.131,.131],NAVY,parts,4)
    c=J(8)+[.015,-.025,.015]
    loft(8,[c+[0,-.075,0],c,c+[0,.075,0]],[(.063,.063),(.095,.095),(.063,.063)],
         SKIN,parts,6,([1,0,0],[0,0,1]))
    local=[];M=ref.bones[1];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    loft(1,[[0,-.06,0],[0,.14,0]],[(.20,.145),(.205,.145)],PANTS,local,10,([1,0,0],[0,0,1]));parts.extend(transform(p,J(1),ax)for p in local)
    for thigh,knee,foot in [(14,15,16),(19,20,21)]:
     for bone,start,end,ra,rb in [(thigh,J(thigh),J(knee),.135,.115),(knee,J(knee),J(foot),.117,.105)]:
      delta=end-start;loft(bone,[start-delta*.06,start+delta*.55,end+delta*.08],[(ra,ra*.93),(ra*.94,ra*.91),(rb,rb*.91)],PANTS,parts,6)
     # Round the knee underneath both overlapping trouser segments.
     ball(thigh,J(knee),[.118,.112,.116],PANTS,parts,4)
     # Shoes share a horizontal toe frame, with the heel bound to the ankle.
     toe=17 if foot==16 else 22;axes=ref.bones[toe][:3,:3];origin=J(toe)
     for bone,specs in [(foot,[(-.205,.10,.085),(-.10,.155,.11),(.04,.115,.112)]),(toe,[(-.04,.115,.112),(.13,.10,.111),(.235,.066,.088)])]:
      rings=[];local=[]
      for z,h,w in specs:
       rings.append(np.array([[-w,-.027,z],[-w,.012,z],[-w,.65*h,z],[-.62*w,h,z],[.62*w,h,z],[w,.65*h,z],[w,.012,z],[w,-.027,z]]))
      shoe=ring_mesh(bone,rings,np.array([226,224,215.]),local)
      shoe.col[shoe.pos.mean(1)[:,1]<.012]=[148,147,141]
      # Small white tongue / toe colour regions are the shoe surface itself.
      parts.extend(transform(p,origin,axes)for p in local)
    # Bulging wallet and a visible paper edge below the rear hem.
    local=[];M=ref.bones[1];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    def box(bone,lo,hi,col,parts):
     v=[[x,y,z]for x in [lo[0],hi[0]]for y in [lo[1],hi[1]]for z in [lo[2],hi[2]]]
     return mesh(bone,v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],col,parts)
    box(1,[-.18,-.10,-.20],[-.035,.002,-.157],[90,51,31],local)
    box(1,[-.168,.003,-.192],[-.048,.022,-.168],[218,200,162],local)
    parts.extend(transform(p,J(1),ax)for p in local)
    head(ref,parts)
    parts=intake.hide_unused(ref,parts)
    for bone in sorted({p.bone for p in parts}):
     ps=[p for p in parts if p.bone==bone and p.uv is None]
     if not ps:continue
     joined=intake.Part(bone,np.concatenate([p.pos for p in ps]),np.concatenate([p.col for p in ps]),None,'ff7_color')
     keep=np.linalg.norm(np.cross(joined.pos[:,1]-joined.pos[:,0],joined.pos[:,2]-joined.pos[:,0]),axis=1)>1e-12;joined.pos,joined.col=joined.pos[keep],joined.col[keep]
     parts=[p for p in parts if not(p.bone==bone and p.uv is None)]+[joined]
     conform_edges(joined);n=corner_normals(joined.pos.reshape(-1,3)).reshape(-1,3,3);light=intake.LIGHT/np.linalg.norm(intake.LIGHT);joined.col*=(.64+.36*np.maximum(0,n@light))[:,:,None]
    ref.starter=source;raw=out.with_suffix('.raw.glb')
    intake.write_gltf(ref,parts,raw,None,{'author':'codex-models','concept':'CA-11-george','recipe':'mod/graphics/source/models/george_combat.py','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'status':'WIP'})
    doc,blob=templates._read_glb(raw);doc['extras']['fs7_kit']={'lit':True};doc['extras'].pop('fs7_surface_finish',None);templates._write_glb(raw,doc,blob)
    result=finish(raw,out);raw.unlink();return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();print(build(args.source,args.out))
