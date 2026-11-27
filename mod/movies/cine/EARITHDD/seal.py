"""The seal's complete path; contacts follow the original soundtrack's plinks.

All positions share the altar coordinates. The first bounce remains f761, where
ANCNT2 starts the Seinfeld closing theme. No retained picture is needed for the tail.
"""
CONTACTS = [(761, (-.3, .5, .045)), (815, (-.1, -2.0, .045)),
            (859, (0, -3.8, -.195)), (890, (0, -4.8, -.435)),
            (919, (0, -5.8, -.675)), (949, (0, -6.8, -.915)),
            (1000, (0, -8.1, -1.255))]
HEIGHTS = [.8, .48, .37, .32, .28, .24]


def position(f):
    if f <= 761:
        t=max(0, min(1, (f-669)/92))
        return (-.3, .5, 1.19 - 1.145*t*t)
    for ((a,p),(b,q)), height in zip(zip(CONTACTS,CONTACTS[1:]),HEIGHTS):
        if f<=b:
            t=(f-a)/(b-a)
            return tuple(p[i]+(q[i]-p[i])*t + (4*height*t*(1-t) if i==2 else 0) for i in range(3))
    return (0, -8.1, -1.255-(f-1000)*.012)


def build(c, first, last):
    import altar
    import bmesh
    from mathutils import Matrix
    altar.build(c)
    material=altar.stone(c,'altar stair stone',((.025,.036,.055),(.13,.16,.20)))
    bm=bmesh.new()
    for i in range(4):
        # Each tread is a metre long, centred under its soundtrack contact.
        y=-3.8-i;top=-.24*(i+1)
        verts=bmesh.ops.create_cube(bm,size=1)['verts']
        for v in verts:
            v.co=Matrix.Translation((0,y,(-1.31+top)/2)) @ Matrix.Diagonal((2.1,1.05,top+1.31,1)) @ v.co
    c.mesh_object('altar steps',bm,[material])
    ball=c.prop('orb',radius=.045,strength=.7)
    for f in range(first,last+1):ball.key(f,pos=position(f),ease='linear')
    # Green/white clouds give the glowing seal a surface at close range.
    o=ball.obj
    for material in o.data.materials:
        if not material.use_nodes:continue
        nt=material.node_tree
        shaders=[n for n in nt.nodes if n.type in ('BSDF_PRINCIPLED','EMISSION')]
        for shader in shaders:
            noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=7
            noise.inputs['Detail'].default_value=3;noise.inputs['Roughness'].default_value=.7
            ramp=nt.nodes.new('ShaderNodeValToRGB')
            ramp.color_ramp.elements[0].position=.35;ramp.color_ramp.elements[0].color=(.025,.3,.19,1)
            ramp.color_ramp.elements[1].position=.65;ramp.color_ramp.elements[1].color=(.16,.7,.45,1)
            nt.links.new(noise.outputs['Fac'],ramp.inputs[0])
            key='Color' if shader.type=='EMISSION' else 'Emission Color'
            nt.links.new(ramp.outputs[0],shader.inputs[key])
    return ball


def ripples(c):
    import altar
    import bmesh
    material=c.principled('water rings',(.14,.38,.38),emission=(.12,.3,.3),strength=.6,alpha=.45)
    rings=[]
    for delay in (0,6,13):
        bm=bmesh.new();altar.ring(bm,1,0,.008)
        o=c.mesh_object('seal ripple',bm,[material]);o.location=(0,-8.1,-1.285)
        rings.append((delay,o))
    def update(f):
        for delay,o in rings:
            t=f-1000-delay
            o.hide_render=t<=0
            r=max(.001,t*.025)
            o.scale=(r,r,1)
    c.each_frame(update)
