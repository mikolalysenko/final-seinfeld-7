"""Original chair geometry on ITHOS-09 native attachments."""
import numpy as np

def spoked_hub(centre, inner_radius, rim_sides):
    """A closed hexagonal hub and six tapered spokes on one indexed surface."""
    centre = np.asarray(centre, dtype=float)
    vertices, faces = [], []

    def point(x, radius, angle):
        vertices.append(centre + [x, radius*np.sin(angle), radius*np.cos(angle)])
        return len(vertices)-1

    # A tip sits on the flat inner wall of the octagonal tyre.
    def rim(angle):
        half = np.pi/rim_sides
        return inner_radius*np.cos(half)/np.cos(angle % (2*half)-half)

    count = 6
    step = 2*np.pi/count
    tip_angle = .009/inner_radius
    front, back, tips = [], [], []
    for i in range(count):
        angle = i*step
        front.append(point(.012, .046, angle-step/2))
        back.append(point(-.012, .046, angle-step/2))
        tips.append([point(0, rim(t), t) for t in [angle-tip_angle, angle+tip_angle]])
    face_centre = point(.021, 0, 0)
    rear_centre = point(-.021, 0, 0)
    for i, (left, right) in enumerate(tips):
        j = (i+1) % count
        f, g, b, c = front[i], front[j], back[i], back[j]
        faces.extend([
            (face_centre,g,f), (rear_centre,b,c),
            (f,g,right), (f,right,left), (b,right,c), (b,left,right),
            (b,f,left), (g,c,right),
        ])
    return np.asarray(vertices), np.asarray(faces)


def append_geometry(mesh, joint):
    J = joint
    # Original compact hospital chair, preserving each native wheel/fork attachment.
    STEEL=(155,164,173); TYRE=(35,36,40); SEAT=(40,56,78)
    def box(b,lo,hi,col):
        v=[[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
        f=[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)]
        mesh(b,v,f,col)
    def bar(b,a,z,r=.018,col=STEEL):
        a=np.array(a,float);z=np.array(z,float);d=z-a;d/=np.linalg.norm(d)
        u=np.cross(d,[0,0,1.]);
        if np.linalg.norm(u)<.01:u=np.cross(d,[0,1.,0])
        u/=np.linalg.norm(u);v=np.cross(d,u)
        pts=[c+r*(np.cos(i*np.pi/2)*u+np.sin(i*np.pi/2)*v) for c in (a,z) for i in range(4)]
        mesh(b,pts,[(i,(i+1)%4,(i+1)%4+4) for i in range(4)]+[(i,(i+1)%4+4,i+4) for i in range(4)],col)
    def wheel(b,c,r,w,n=8,hollow=True):
        c=np.array(c,float);v=[]
        if hollow:
            for x,rad in [(-w,r),(w,r),(-w,r*.78),(w,r*.78)]:
                v.extend([c+[x,np.sin(i*2*np.pi/n)*rad,np.cos(i*2*np.pi/n)*rad] for i in range(n)])
            faces=[]
            for a,z in [(0,n),(3*n,2*n),(2*n,0),(n,3*n)]:
                for i in range(n):
                    j=(i+1)%n;faces.extend([(a+i,a+j,z+j),(a+i,z+j,z+i)])
            mesh(b,v,faces,TYRE)
            vertices, spokes = spoked_hub(c, r*.78, n)
            mesh(b, vertices, spokes, STEEL)
        else:
            for x in (-w,w):v.extend([c+[x,np.sin(i*2*np.pi/n)*r,np.cos(i*2*np.pi/n)*r] for i in range(n)])
            faces=[]
            for i in range(n):
                j=(i+1)%n;faces.extend([(i,j,j+n),(i,j+n,i+n)])
            faces.extend([(0,i+1,i) for i in range(1,n-1)])
            faces.extend([(n,n+i,n+i+1) for i in range(1,n-1)])
            mesh(b,v,faces,TYRE)
    box(18,[-.29,.50,-.30],[.29,.535,.28],SEAT)
    box(18,[-.29,.53,-.33],[.29,.94,-.295],SEAT)
    box(18,[-.30,.23,.44],[.30,.25,.83],STEEL)
    for side in (-1,1):
        x=side*.32
        for a,z in [([x,.22,.48],[x,.95,-.34]),([x,.95,-.34],[x,1.0,-.49]),([x,.78,-.32],[x,.78,.31])]:bar(18,a,z)
        wheel(25,[side*.44,.385,-.16],.39,.025)
    for b,f in ((20,21),(23,24)):
        bar(b,J(b),J(f),.025)
        wheel(f,J(f),.09,.035,n=4,hollow=False)


def refit(source, destination):
    """Replace only the crossing spoke strips of the finished ITHOS-09 intake."""
    import copy
    from fs7 import intake
    from fs7.fieldmodel.gltf import ELEMENT_ARRAY_BUFFER, FLOAT, USHORT, Gltf, Writer

    g = Gltf(source)
    index = next(i for i,m in enumerate(g.doc["meshes"]) if m["name"] == "part25")
    prim, = g.doc["meshes"][index]["primitives"]
    attrs = {k: g.accessor(v) for k,v in prim["attributes"].items()}
    indices = g.accessor(prim["indices"]).astype(int).reshape(-1,3)
    points = attrs["POSITION"][indices]
    old = np.isclose(abs(points[:,:,0]), .44, atol=1e-5).all(1)
    if old.sum()!=24 or np.any(attrs["JOINTS_0"][:,0]!=25):
        raise ValueError("Expected the two original strip-spoked wheels on joint 25")
    kept, remap = np.unique(indices[~old].ravel(), return_inverse=True)
    attributes = {name:[array[kept]] for name,array in attrs.items()}
    triangles = [remap.reshape(-1,3)]
    joint, weight = attrs["JOINTS_0"][0], attrs["WEIGHTS_0"][0]
    # Tyres keep their original indexed positions, paint and hard/soft normals.
    # Each new visible face of the steel shares its neighbour's corner position.
    offset = len(kept)
    for side in (-1,1):
        v, faces = spoked_hub((side*.44,.385,-.16), .39*.78, 8)
        p = v[faces]
        normal = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        light = np.array([.3,.8,.5]); light /= np.linalg.norm(light)
        shade = .66+.17*np.maximum(0,normal@light)
        # Slightly deepen the lower steel as on the chair frame.
        y = np.clip((p[:,:,1]-.08)/.61,0,1)
        rgb = np.array([155,164,173])*(shade[:,None,None] + .06*y[:,:,None])
        n = len(faces)*3
        attributes["POSITION"].append(p.reshape(-1,3))
        attributes["NORMAL"].append(np.repeat(normal,3,axis=0))
        attributes["COLOR_0"].append(intake.srgb_to_linear(rgb.reshape(-1,3)/255))
        attributes["JOINTS_0"].append(np.tile(joint,(n,1)))
        attributes["WEIGHTS_0"].append(np.tile(weight,(n,1)))
        triangles.append(offset + np.arange(n).reshape(-1,3))
        offset += n
    w = Writer()
    w.doc = copy.deepcopy(g.doc)
    w.bin = bytearray(g.buffer(0))
    out = w.doc["meshes"][index]["primitives"][0]
    out["indices"] = w.accessor(np.concatenate(triangles).ravel(), "SCALAR", USHORT, ELEMENT_ARRAY_BUFFER)
    for name, arrays in attributes.items():
        values = np.concatenate(arrays)
        out["attributes"][name] = w.accessor(values, "VEC"+str(values.shape[1]),
                                               USHORT if name=="JOINTS_0" else FLOAT,
                                               minmax=name=="POSITION")
    compact = Writer()
    intake._compact(w.doc,bytes(w.bin),compact)
    for key, value in w.doc.items():
        if key not in ("buffers","bufferViews","accessors"):
            compact.doc[key] = value
    compact.save(destination)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=refit.__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    refit(args.source,args.destination)
