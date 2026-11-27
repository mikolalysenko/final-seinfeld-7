"""Authored Mr. Pitt for the tower-office cinematics.

Builds a distinct sculpt from the established cinematic topology, then a closed
white suit, two hands and silver cutlery. No AI generation or original movie
character is used. The caller supplies the existing Frank neutral source blend;
it is read only. Every call creates separate scene objects and materials.
"""


def build(source):
    """Return a parent, new objects and head without replacing the caller's scene."""
    import bpy
    import bmesh
    import math
    from mathutils import Vector, Matrix
    source = str(source)
    # Register the source with Cine's Python file-read dependency tracker.
    with open(source, 'rb') as stream:
        stream.read(1)
    before = set(bpy.data.objects)
    with bpy.data.libraries.load(source, link=False) as (available, loaded):
        if 'head' not in available.objects:
            raise ValueError('Pitt requires the neutral cinematic head source')
        loaded.objects = ['head']
    head = loaded.objects[0]
    head.data = head.data.copy()
    for i, material in enumerate(head.data.materials):
        head.data.materials[i] = material.copy()
    bpy.context.scene.collection.objects.link(head)
    # Normalize the imported portrait to the same study position.
    for v in head.data.vertices:v.co.x+=.059956;v.co.z+=.921
    import numpy as np
    co=np.array([tuple(v.co) for v in head.data.vertices]);x,y,z=co.T
    me=head.data
    tex=next(n.image for m in me.materials for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image)
    w,h=tex.size;im=np.asarray(tex.pixels[:],dtype=np.float32).reshape(h,w,4)
    uv=np.empty(len(me.loops)*2,np.float32);me.uv_layers.active.data.foreach_get('uv',uv);uv=uv.reshape(-1,2)
    ix=np.clip((uv[:,0]*(w-1)).astype(int),0,w-1);iy=np.clip((uv[:,1]*(h-1)).astype(int),0,h-1)
    ids=np.empty(len(me.loops),np.int32);me.loops.foreach_get('vertex_index',ids)
    rgb=np.zeros((len(me.vertices),3));count=np.zeros(len(me.vertices));np.add.at(rgb,ids,im[iy,ix,:3]);np.add.at(count,ids,1);rgb/=np.maximum(1,count[:,None])
    # Sculpt a separate elderly face from the shared topology; preserve every UV.
    front=np.clip((-y+.015)/.07,0,1)
    new=co.copy();new[:,0]*=.88
    for side in (-1,1):
     eye=np.exp(-.5*((x-side*.052)/.026)**2-.5*((z-1.603)/.022)**2)*front
     new[:,2]-=(z-1.603)*.80*eye
     brow=np.exp(-.5*((x-side*.024)/.014)**2-.5*((z-1.634)/.010)**2)*front
     new[:,2]+=.005*brow
    nose=np.exp(-.5*(x/.018)**2-.5*((z-1.558)/.031)**2)*front
    new[:,1]-=.014*nose;new[:,2]-=.004*nose
    lower=np.clip((1.68-z)/.12,0,1);new[:,2]-=.010*lower
    # An authored hair boundary and eyebrow pigment mask; geometry is continuous.
    # An authored front-view hair boundary, projected onto the source mesh. This
    # keeps dark forehead creases out of the silver mask. The unseen rear is a
    # separate smooth spatial region, never a per-texel deformation weight.
    pos=np.array([0,-1.0,1.66]);target=np.array([0,.02,1.64]);forward=target-pos;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward);v=co-pos;depth=v@forward;u=320+(640*65/36)*(v@right)/depth;vv=320-(640*65/36)*(v@up)/depth
    polygon=[(-100,-100),(740,-100),(740,354),(454,354),(440,378),(430,410),(420,428),(416,386),(418,346),(414,306),(406,271),(394,247),(365,239),(344,246),(320,253),(288,240),(258,235),(239,246),(227,277),(222,316),(218,352),(214,389),(210,421),(201,403),(195,380),(185,354),(-100,354)]
    inside=np.zeros(len(co),bool)
    for i,(ax,ay) in enumerate(polygon):
     bx,by=polygon[(i+1)%len(polygon)];inside^=((ay>vv)!=(by>vv)) & (u<(bx-ax)*(vv-ay)/(by-ay+1e-12)+ax)
    rear=np.clip((y-.030)/.025,0,1)*np.clip((z-1.515)/.025,0,1)
    mask=np.maximum(inside.astype(float),rear)
    # Grey eyebrows use pigment only; never drive geometry from a texture mask.
    brow_region=np.exp(-.5*((abs(x)-.045)/.030)**8-.5*((z-1.635)/.012)**8)*front
    brow_pigment=np.clip((.72-rgb[:,0])/.18,0,1)
    mask=np.maximum(mask,brow_region*brow_pigment)
    # Reduce the tall quiff and rear volume, retaining the original strand relief.
    new[:,2]-=.48*np.maximum(z-1.685,0)
    new[:,1]-=np.maximum(y-.035,0)*.28
    for v,p in zip(head.data.vertices,new):v.co=p
    attribute=head.data.color_attributes.new(name='Pitt white hair',type='FLOAT_COLOR',domain='CORNER');corner_mask=mask[ids];rgba=np.column_stack((corner_mask,corner_mask,corner_mask,np.ones(len(corner_mask)))).astype(np.float32);attribute.data.foreach_set('color',rgba.ravel())
    for m in head.data.materials:
     nt=m.node_tree;bs=nt.nodes.get('Principled BSDF');original=bs.inputs['Base Color'].links[0].from_socket
     bw=nt.nodes.new('ShaderNodeRGBToBW');nt.links.new(original,bw.inputs[0]);level=nt.nodes.new('ShaderNodeMath');level.operation='MULTIPLY_ADD';level.inputs[1].default_value=.65;level.inputs[2].default_value=.40;nt.links.new(bw.outputs[0],level.inputs[0]);mix=nt.nodes.new('ShaderNodeMixRGB');mix.blend_type='MIX';att=nt.nodes.new('ShaderNodeVertexColor');att.layer_name='Pitt white hair';nt.links.new(att.outputs['Color'],mix.inputs[0]);nt.links.new(original,mix.inputs[1]);nt.links.new(level.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.72;bs.inputs['Metallic'].default_value=0;bs.inputs['Specular IOR Level'].default_value=.18
    def mat(name,color,rough=.7,metal=0):
     m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
    white=mat('ivory wool',(.79,.79,.75),.86);shirt=mat('white cotton',(.91,.91,.87),.85);vest=mat('pale grey waistcoat',(.49,.51,.51),.85);tie=mat('silver silk tie',(.19,.23,.27),.34);skin=mat('Pitt neck and hands',(.61,.36,.20),.8);black=mat('polished black shoes',(.016,.019,.024),.25);silver=mat('polished silver',(.63,.68,.72),.2,.8)
    def mesh(name,verts,faces,m):
     me=bpy.data.meshes.new(name);me.from_pydata(verts,[],faces);me.update();ob=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(ob);me.materials.append(m)
     for p in me.polygons:p.use_smooth=True
     return ob

    def ellipsoid(name,loc,radius,m):
     bm=bmesh.new();bmesh.ops.create_uvsphere(bm,u_segments=32,v_segments=20,radius=1)
     for v in bm.verts:v.co=Vector(loc)+Vector([v.co[i]*radius[i] for i in range(3)])
     me=bpy.data.meshes.new(name);bm.to_mesh(me);bm.free();o=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(o);me.materials.append(m)
     for p in me.polygons:p.use_smooth=True
     return o

    def tube(name,centers,radii,m,N=32):
     centers=[Vector(p) for p in centers];radii=[Vector((r,r) if isinstance(r,(int,float)) else r) for r in radii]
     if len(centers)>2:
      def cat(a,b,c,d,t):return .5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t)
      cc=[];rr=[]
      for j in range(len(centers)-1):
       for k in range(8):
        t=k/8;ids=[max(0,j-1),j,j+1,min(len(centers)-1,j+2)];cc.append(cat(*[centers[i] for i in ids],t));rr.append(cat(*[radii[i] for i in ids],t))
      centers=cc+[centers[-1]];radii=rr+[radii[-1]]
     verts=[];faces=[]
     for j,p in enumerate(centers):
      tangent=Vector(centers[min(len(centers)-1,j+1)])-Vector(centers[max(0,j-1)]);axis=tangent.normalized();right=Vector((1,0,0));right=(right-axis*right.dot(axis)).normalized();up=axis.cross(right);r=radii[j];r=(r,r) if isinstance(r,(float,int)) else r
      for i in range(N):
       a=math.tau*i/N;verts.append(tuple(Vector(p)+right*(r[0]*math.cos(a))+up*(r[1]*math.sin(a))))
     for j in range(len(centers)-1):
      for i in range(N):faces.append((j*N+i,j*N+(i+1)%N,(j+1)*N+(i+1)%N,(j+1)*N+i))
     faces.extend([tuple(reversed(range(N))),tuple(range((len(centers)-1)*N,len(centers)*N))]);return mesh(name,verts,faces,m)

    def patch(name,points,m,thick=.003):
     clothing=any(word in name for word in ('waistcoat','shirt opening','jacket lapel','silk tie','breast pocket','pocket square'))
     if clothing:
      from mathutils.geometry import tessellate_polygon
      bm=bmesh.new();vs=[bm.verts.new(p) for p in points];index={tuple(p):i for i,p in enumerate(points)}
      for tri in tessellate_polygon([[Vector(p) for p in points]]):bm.faces.new([vs[v] for v in tri])
      for _ in range(3):bmesh.ops.subdivide_edges(bm,edges=list(bm.edges),cuts=1,use_grid_fill=True)
      offset=.004 if name=='waistcoat' else (.012 if name=='silk tie' else .008)
      for v in bm.verts:
       x,y,z=v.co
       for j in range(len(profiles)-1):
        if profiles[j][0]<=z<=profiles[j+1][0]:
         a,b=profiles[j],profiles[j+1];t=(z-a[0])/(b[0]-a[0]);rx=a[1]+(b[1]-a[1])*t;ry=a[2]+(b[2]-a[2])*t;break
       else:rx,ry=profiles[-1][1:]
       v.co.y=-ry*math.sqrt(max(.02,1-(x/rx)**2))-offset
      me=bpy.data.meshes.new(name);bm.to_mesh(me);bm.free();o=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(o);me.materials.append(m)
      for p in me.polygons:p.use_smooth=True
      solid=o.modifiers.new('fabric thickness','SOLIDIFY');solid.thickness=thick
     else:
      n=len(points);v=list(points)+[(x,y+thick,z) for x,y,z in points];f=[tuple(range(n)),tuple(reversed(range(n,n*2)))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)];o=mesh(name,v,f,m)
     be=o.modifiers.new('soft sewn edge','BEVEL');be.width=.001;be.segments=3;return o

    def unite(objects,name,voxel=.003):
     bpy.ops.object.select_all(action='DESELECT')
     for o in objects:o.select_set(True)
     ob=objects[0];bpy.context.view_layer.objects.active=ob;bpy.ops.object.join();ob.name=name
     bm=bmesh.new();bm.from_mesh(ob.data);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(ob.data);bm.free();ob.data.remesh_voxel_size=voxel;bpy.ops.object.voxel_remesh();mod=ob.modifiers.new('cloth continuity','SMOOTH');mod.factor=.7;mod.iterations=24;bpy.ops.object.modifier_apply(modifier=mod.name)
     for p in ob.data.polygons:p.use_smooth=True
     return ob

    # Close the UV-seam duplicates without losing corner UVs or hair colours.
    # A curved trim rises only behind the jaw, removing the imported collar.
    bm=bmesh.new();bm.from_mesh(head.data)
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-6)
    def rear_trim(y):
        t=max(0,min(1,y/.035))
        return .014*t*t*(3-2*t)
    for v in bm.verts:v.co.z-=rear_trim(v.co.y)
    normal=Vector((0,-.4,1));origin=Vector((0,0,1.49))
    bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=1e-7,plane_co=origin,plane_no=normal)
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if normal.dot(v.co-origin)<-1e-7],context='VERTS')
    rim={e for e in bm.edges if e.is_boundary and all(abs(normal.dot(v.co-origin))<1e-5 for v in e.verts)}
    assert rim, 'Missing Pitt neck trim boundary'
    # Original seam gaps can join the cut. Close complete boundary loops rather
    # than only coplanar edges, which would leave a slit under the hair.
    boundary={e for e in bm.edges if e.is_boundary};complete=[]
    while boundary:
        first=boundary.pop();stack=[first];group={first}
        while stack:
            edge=stack.pop()
            for v in edge.verts:
                for e in v.link_edges:
                    if e in boundary:boundary.remove(e);group.add(e);stack.append(e)
        if group & rim:complete.extend(group)
    for v in bm.verts:v.co.z+=rear_trim(v.co.y)
    underside=mat('Pitt lower head',(.61,.36,.20),.8)
    nt=underside.node_tree;bs=nt.nodes['Principled BSDF']
    coordinates=nt.nodes.new('ShaderNodeTexCoord');xyz=nt.nodes.new('ShaderNodeSeparateXYZ')
    ramp=nt.nodes.new('ShaderNodeMapRange');ramp.inputs['From Min'].default_value=.035;ramp.inputs['From Max'].default_value=.065;ramp.clamp=True
    mix=nt.nodes.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.61,.36,.20,1);mix.inputs[2].default_value=(.53,.55,.56,1)
    nt.links.new(coordinates.outputs['Object'],xyz.inputs[0]);nt.links.new(xyz.outputs['Y'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],mix.inputs[0]);nt.links.new(mix.outputs[0],bs.inputs['Base Color'])
    head.data.materials.append(underside);mi=len(head.data.materials)-1
    filled=bmesh.ops.holes_fill(bm,edges=complete,sides=0)
    for f in filled.get('faces',[]):f.material_index=mi;f.smooth=True
    bm.to_mesh(head.data);bm.free();head.data.update()
    neck=tube('smooth neck',[(0,0,1.36),(0,0,1.42),(0,.005,1.49),(0,.015,1.54)],[(.052,.051),(.054,.053),(.061,.058),(.068,.065)],skin,64)
    # Closed tailored body, narrow waist, sloped shoulders, slim straight trousers.
    profiles=[(.80,.15,.095),(.84,.16,.10),(.96,.148,.09),(1.10,.135,.085),(1.23,.165,.10),(1.32,.183,.098),(1.37,.174,.08),(1.405,.11,.065),(1.42,.075,.06)]
    coat=tube('tailored jacket',[(0,0,z) for z,x,y in profiles],[(x,y) for z,x,y in profiles],white,64)
    # Front vest follows the underlying chest curvature; lapels rest on its surface.
    patch('waistcoat', [(-.065,-.088,1.38),(.065,-.088,1.38),(.066,-.101,1.22),(.059,-.091,1.01),(0,-.094,.975),(-.059,-.091,1.01),(-.066,-.101,1.22)],vest)
    patch('shirt opening',[(-.050,-.093,1.40),(.050,-.093,1.40),(.033,-.106,1.25),(0,-.109,1.20),(-.033,-.106,1.25)],shirt)
    for side in (-1,1):
     patch('notched jacket lapel',[(side*.062,-.086,1.405),(side*.141,-.079,1.345),(side*.116,-.101,1.302),(side*.141,-.097,1.285),(side*.024,-.100,1.12),(side*.063,-.111,1.30)],white)
     patch('shirt collar',[(side*.004,-.087,1.425),(side*.065,-.069,1.411),(side*.046,-.114,1.323)],shirt)
     tube('trouser leg '+str(side),[(side*.084,0,.85),(side*.087,.0,.70),(side*.092,-.004,.49),(side*.10,0,.26),(side*.10,0,.085)],[(.068,.072),(.077,.072),(.065,.064),(.056,.054),(.054,.052)],white)
     ellipsoid('black shoe '+str(side),(side*.10,-.035,.047),(.057,.105,.047),black)
     # Narrow pressed crease running down each front leg.
     tube('pressed trouser crease '+str(side),[(side*.088,-.075,.72),(side*.092,-.069,.49),(side*.10,-.058,.26),(side*.10,-.055,.13)],[.001]*4,shirt,8)
    patch('silk tie',[(0,-.107,1.395),(.022,-.113,1.365),(.014,-.116,1.31),(.023,-.111,1.16),(0,-.112,1.13),(-.023,-.111,1.16),(-.014,-.116,1.31),(-.022,-.113,1.365)],tie)
    for z in (1.21,1.14,1.07):ellipsoid('waistcoat button',(0,-.106,z),(.005,.002,.005),tie)
    ellipsoid('jacket button',(.025,-.099,1.08),(.006,.003,.006),tie)
    patch('breast pocket welt',[(-.158,-.073,1.292),(-.092,-.097,1.292),(-.092,-.099,1.281),(-.158,-.075,1.281)],vest)
    patch('pocket square',[(-.151,-.075,1.293),(-.143,-.079,1.322),(-.122,-.09,1.306),(-.108,-.096,1.32),(-.100,-.099,1.293)],shirt)
    # Posed sleeve paths: the fork stays raised even as the window explodes.
    hands={};handles={}
    wrists={1:Vector((.14,-.21,1.26)),-1:Vector((-.16,-.25,1.12))};elbows={1:Vector((.24,.015,1.14)),-1:Vector((-.235,.0,1.12))}
    sleeves=[coat]
    for side in (-1,1):
     shoulder=Vector((side*.118,0,1.31));elbow=elbows[side];wrist=wrists[side];tangent=(wrist-elbow).normalized();centers=[shoulder,shoulder.lerp(elbow,.42),elbow,elbow.lerp(wrist,.4),wrist-tangent*.060]
     sleeves.append(tube('jacket sleeve '+str(side),centers,[.069,.064,.056,.046,.031],white))
     # The loft overlaps the jacket naturally; no separate shoulder ball.
     tube('shirt cuff '+str(side),[tuple(wrist-tangent*.065),tuple(wrist-tangent*.037)],[.030,.028],shirt)
     # The grip and utensil share a single coordinate frame. Four curled fingers
     # surround the silver handle, and the opposed thumb meets its near side.
     direction=Vector((-.06,.045,.23)) if side==1 else Vector((0,-.22,-.09));Q=Vector((0,0,1)).rotation_difference(direction.normalized());T=Matrix.Translation(wrist)@Q.to_matrix().to_4x4();parts=[]
     parts.append(tube('wrist skin',[tuple(Q.inverted()@(-tangent*.048)),(.018,.017,-.016)],[.023,.024],skin,24));parts.append(ellipsoid('palm',(.018,.017,-.016),(.025,.017,.043),skin))
     for k in range(4):
      h=.014-k*.018
      pts=[(.024,.014,h),(.017,-.012,h+.002),(-.003,-.014,h),(-.007,-.004,h-.002)]
      parts.append(tube('curled finger',pts,[.008,.008,.007,.006],skin,16))
     parts.append(tube('opposed thumb',[(.033,.019,.014),(.023,-.001,.028),(.010,-.005,.024)],[.011,.010,.009],skin,16))
     hand=unite(parts,'hand '+str(side),.0016);hand.matrix_world=T;hands[side]=hand
     handle=tube('utensil handle '+str(side),[(0,0,-.055),(0,0,.03),(0,0,.105)],[(.006,.003),(.004,.002),(.004,.002)],silver,16);handle.matrix_world=T;handles[side]=handle
     if side==1:
      stem=patch('fork shoulder',[(-.004,-.001,.09),(.004,-.001,.09),(.017,-.001,.125),(-.017,-.001,.125)],silver,.002);stem.matrix_world=T
      for i in range(4):
       x=(i-1.5)*.009;o=tube('fork tine',[(x,0,.124),(x,-.003,.153),(x,-.009,.171)],[.002,.0017,.0008],silver,10);o.matrix_world=T
     else:
      blade=patch('knife blade',[(0,-.001,.08),(.018,-.001,.09),(.019,-.001,.19),(.004,-.001,.218),(-.002,-.001,.21)],silver,.002);blade.matrix_world=T
    unite(sleeves,'continuous tailored jacket',.0025)
    tube('standing shirt collar',[(0,.015,1.395),(0,.015,1.43),(0,.015,1.448)],[(.073,.071),(.072,.070),(.071,.069)],shirt,64)
    # Raise the shoulder line while retaining the planted shoe soles.
    for ob in set(bpy.data.objects)-before:
     if ob.type=='MESH' and ob is not head:
      M=ob.matrix_world.copy()
      for v in ob.data.vertices:
       q=M@v.co;q.z+=.04*max(0,min(1,(q.z-1.0)/.3));v.co=q
      ob.matrix_world=Matrix.Identity(4)
    # Seat the authored grips against the actual silver surface after shoulder fitting.
    from mathutils.bvhtree import BVHTree
    bpy.context.view_layer.update()
    for side in (-1,1):
     hand=hands[side];handle=handles[side];me=handle.data;me.calc_loop_triangles();tree=BVHTree.FromPolygons([handle.matrix_world@v.co for v in me.vertices],[tuple(t.vertices) for t in me.loop_triangles],all_triangles=True)
     nearest=min((tree.find_nearest(v.co)[3],v.index,tree.find_nearest(v.co)[0]) for v in hand.data.vertices)
     distance,index,point=nearest;delta=(point-hand.data.vertices[index].co).normalized()*max(0,distance-.0002)
     for v in hand.data.vertices:v.co+=delta
     hand.data.update()
     cutter=handle.copy();cutter.data=handle.data.copy();bpy.context.scene.collection.objects.link(cutter)
     for v in cutter.data.vertices:v.co+=v.normal*.00025
     cutter.data.update();bpy.context.view_layer.update()
     bpy.ops.object.select_all(action='DESELECT');hand.select_set(True);bpy.context.view_layer.objects.active=hand
     cut=hand.modifiers.new('silver handle clearance','BOOLEAN');cut.operation='DIFFERENCE';cut.solver='EXACT';cut.object=cutter;bpy.ops.object.modifier_apply(modifier=cut.name)
     bpy.data.objects.remove(cutter,do_unlink=True)


    objects = sorted(set(bpy.data.objects)-before, key=lambda o:o.name)
    root = bpy.data.objects.new('Pitt', None)
    bpy.context.scene.collection.objects.link(root)
    for obj in objects:
        obj.parent = root
    return root, objects, head
