"""A single sheet fractures outward in irregular triangles at the point of impact."""
import math
import random
import bpy
from mathutils import Vector


def glass(c, pos, width, height, impact, age=0):
    rng=random.Random(424)
    glass=c.principled("smoked safety glass",(.13,.19,.23),roughness=.16,metallic=.42,alpha=.23)
    edge=c.principled("fracture edge",(.48,.61,.7),metallic=.52,roughness=.22)
    # Shared vertices keep the pane whole on the frame before impact. The
    # changing normals and solid chipped edges catch the exterior searchlight.
    rows,cols=5,7
    grid={}
    for j in range(rows+1):
        for i in range(cols+1):
            x=(i+(rng.uniform(-.28,.28) if 0<i<cols else 0))/cols-.5
            z=(j+(rng.uniform(-.26,.26) if 0<j<rows else 0))/rows
            grid[i,j]=Vector((x*width,0,z*height))
    for j in range(rows):
        for i in range(cols):
            verts=[grid[i,j],grid[i+1,j],grid[i+1,j+1],grid[i,j+1]]
            for ids in ((0,1,2),(0,2,3)):
                tri=[verts[n] for n in ids]
                center=sum(tri,Vector())/3
                me=bpy.data.meshes.new("shard")
                points=[tuple(p-center+Vector((0,d,0))) for d in (-.006,.006) for p in tri]
                me.from_pydata(points,[],[(0,1,2),(5,4,3),(0,3,4,1),(1,4,5,2),(2,5,3,0)])
                me.materials.append(glass);me.materials.append(edge)
                for poly in list(me.polygons)[2:]: poly.material_index=1
                ob=bpy.data.objects.new("window fragment",me)
                c.scene.collection.objects.link(ob)
                start=Vector(pos)+center
                vel=Vector((center.x*.11+rng.uniform(-.05,.05),-rng.uniform(.17,.46),
                            rng.uniform(.02,.17)+.05*(center.z-height*.45)))
                axis=Vector((rng.uniform(-.25,.25),rng.uniform(-.18,.18),rng.uniform(-.2,.2)))
                for f in range(c.first,c.last+1):
                    t=max(0,f-impact+age)
                    ob.location=start+vel*t+Vector((0,0,-.010*t*t))
                    ob.rotation_euler=tuple(axis*t)
                    ob.keyframe_insert("location",frame=f)
                    ob.keyframe_insert("rotation_euler",frame=f)
