"""Small authored white birds for the cut to the reclaimed city."""
import math
from mathutils import Vector,Matrix

def body(c):
 import bmesh
 bm=bmesh.new();white=c.principled('flock feather',(.72,.75,.77),roughness=.9);grey=c.principled('flock beak',(.17,.18,.16),roughness=.8)
 for center,radii in [((0,.01,0),(.065,.15,.06)),((0,-.12,.04),(.035,.07,.035)),((0,-.18,.065),(.038,.043,.04)),((0,.17,-.005),(.045,.08,.015))]:
  result=bmesh.ops.create_uvsphere(bm,u_segments=16,v_segments=10,radius=1)
  for v in result['verts']:v.co=Vector((v.co.x*radii[0],v.co.y*radii[1],v.co.z*radii[2]))+Vector(center)
 result=bmesh.ops.create_cone(bm,cap_ends=True,segments=12,radius1=.015,radius2=0,depth=.055)
 for v in result['verts']:v.co=Matrix.Rotation(math.pi/2,3,'X')@v.co+Vector((0,-.235,.06))
 for f in {f for v in result['verts'] for f in v.link_faces}:f.material_index=1
 return c.mesh_object('white bird body',bm,[white,grey],smooth=True),{}

def wing(c,side):
 import bmesh
 bm=bmesh.new();mat=c.principled('flock flight feather',(.79,.81,.82),roughness=.9)
 outline=[(0,-.05),(.12,-.055),(.28,-.015),(.48,.055),(.42,.12),(.38,.19),(.30,.17),(.22,.19),(.12,.135),(0,.06)]
 rings=[[bm.verts.new((side*x,y,z)) for x,y in outline] for z in [-.004,.004]];bm.faces.new(rings[0][::-1]);bm.faces.new(rings[1])
 for i in range(len(outline)):j=(i+1)%len(outline);bm.faces.new((rings[0][i],rings[0][j],rings[1][j],rings[1][i]))
 return c.mesh_object('white flight wing',bm,[mat],smooth=False),{}

def build(c,first=633,last=799,dense=False):
 from air_bud import Dog
 times=[first+i/(8 if dense else 1) for i in range((last-first)*(8 if dense else 1)+1)]
 for index,start in enumerate([738,746,754,762,770]):
  parts=[c.prop(body,name=f'flock {index} body')]+[c.prop(lambda stage,s=s:wing(stage,s),name=f'flock {index} wing {s}') for s in [-1,1]]
  for part in parts:part.visible(first,False);part.visible(start,True);part.visible(start+50,False)
  for f in times:
   t=f-start;root=(12-.5*t,-49+.18*t+[-.8,1,.2,-.7,.4][index],8.5-.02*t+[.4,-.2,1,.1,-.3][index]);M=Matrix.Translation(Vector(root))@Matrix.Rotation(math.radians(-110),4,'Z')@Matrix.Rotation(math.radians(3),4,'X')
   Dog._key(parts[0],f,M,'linear')
   for part,side in zip(parts[1:],[-1,1]):
    W=M@Matrix.Translation((side*.045,0,.01))@Matrix.Rotation(math.radians(-side*45*math.sin(2*math.pi*(f/8+index*.17))),4,'Y');Dog._key(part,f,W,'linear')
