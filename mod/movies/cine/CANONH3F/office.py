"""One authored office for all three Pitt shots, with retained weapon cutaways."""
import math,random
from pathlib import Path
import bpy
from mathutils import Vector
from geometry import mat,mesh,ellipsoid,cube


def build(c,shot):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'tools/cine'))
    import pitt
    sys.path.pop(0)
    sc=c.scene
    source=Path(c.job['cast'])/'build/frank-neutral.blend'
    root,cast,head=pitt.build(source)
    # This custom model uses a raw source, not Actor's canonical-part registry.
    reads=getattr(sys.modules.get('__main__'),'READS',None)
    if reads is not None:reads.paths.add(str(source.resolve()))
    lights={}
    rng=random.Random(364)
    wood=mat('dark walnut',(.046,.022,.013),.42)
    gold=mat('aged brass',(.28,.19,.065),.32,.65)
    # Small serving table, plate and the muffin top are the only foreground gag.
    tabletop=cube('serving table',(-.07,-.52,1.015),(.55,.39,.045),wood,.018)
    cube('table brass rim',(-.07,-.52,1.035),(.555,.395,.008),gold,.004)
    for x in [-.28,.14]:
     for y in [-.67,-.37]:cube('table leg',(x,y,.5),(.028,.028,1),wood,.004)
    plate=mat('ivory porcelain',(.84,.84,.77),.2)
    # Lathe profile for a continuous shallow dish.
    verts=[];faces=[];N=96;profile=[(.001,1.046),(.09,1.046),(.12,1.050),(.137,1.061),(.142,1.064),(.143,1.059),(.121,1.045),(.09,1.041),(.001,1.041)]
    for r,z in profile:
     for i in range(N):a=i*math.tau/N;verts.append((-.07+r*math.cos(a),-.52+r*math.sin(a),z-.002))
    for j in range(len(profile)-1):
     for i in range(N):faces.append((j*N+i,j*N+(i+1)%N,(j+1)*N+(i+1)%N,(j+1)*N+i))
    mesh('plated muffin top',verts,faces,plate)
    cake=mat('golden muffin crust',(.46,.21,.065),.94);berry=mat('baked blueberries',(.035,.017,.026),.9)
    ellipsoid('single muffin top',(-.07,-.52,1.073),(.078,.072,.029),cake)
    for i in range(16):
     a=rng.random()*math.tau;r=rng.random()*.065;x=-.07+r*math.cos(a);y=-.52+r*math.sin(a);z=1.073+.029*math.sqrt(max(.02,1-(r/.078)**2));ellipsoid('muffin blueberry',(x,y,z),(.005,.006,.0025),berry)
    # Warm pillar lamps plus cool night reflection; the same rig serves all shots.
    c.ambient(.25,(.012,.024,.030))
    for name,pos,target,energy,color,size in [('office softbox',(0,1.3,2.7),(0,0,1.15),32,(1,.73,.45),2),('night window',(0,-2.0,2.0),(0,0,1.2),28,(.45,.64,.75),2.8),('sconce left',(-1.35,-1.95,2.12),(0,0,1.4),16,(1,.70,.35),.4),('sconce right',(1.35,-1.95,2.12),(0,0,1.4),16,(1,.70,.35),.4)]:
     o=bpy.data.objects.new(name,bpy.data.lights.new(name,'AREA'));sc.collection.objects.link(o);o.location=pos;o.data.energy=energy;o.data.color=color;o.data.shape='DISK';o.data.size=size;o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler();c.lights_used.append(['office area',name,energy,list(color)]);lights[name]=o

    # A tiny forkful makes his interrupted meal readable in the side view.
    morsel = ellipsoid('forkful of muffin',(.098,-.178,1.463),(.012,.009,.008),cake)
    # Give Pitt subtle living aristocratic poise: neck pivot for his head, elbow pivot for his
    # fork hand + muffin morsel, so he breathes and reacts with dignified aplomb instead of freezing.
    head_piv = bpy.data.objects.new('Pitt head pivot', None)
    sc.collection.objects.link(head_piv)
    head_piv.location = (0.0, 0.008, 1.495)
    head_piv.parent = root
    bpy.context.view_layer.update()
    hm = head.matrix_world.copy()
    head.parent = head_piv
    head.matrix_world = hm
    fork_piv = bpy.data.objects.new('Pitt fork pivot', None)
    sc.collection.objects.link(fork_piv)
    fork_piv.location = (0.20, -0.05, 1.21)
    fork_piv.parent = root
    bpy.context.view_layer.update()
    for obj in list(cast) + [morsel]:
        if obj is morsel or obj.name in ('hand 1', 'utensil handle 1', 'fork shoulder') or obj.name.startswith('fork tine'):
            om = obj.matrix_world.copy()
            obj.parent = fork_piv
            obj.matrix_world = om
    if shot == 1:
        import gang
        from window_view import MARKS, at
        for f in range(c.first,c.last+1):
            x,top,_,_,_,foot=at(MARKS,f)
            scale=(foot-top)/1.75*(1.42-.16*f/59)
            # Subtle aristocratic breath + dignified head turn toward flashes at f15 and f35
            breath = math.sin(f * math.tau / 64.0)
            gl1 = math.exp(-((f - 19.0) / 5.5) ** 2)
            gl2 = math.exp(-((f - 39.0) / 6.0) ** 2)
            root.location = (0.0, 0.0, 0.003 * breath)
            root.rotation_euler = (math.radians(-0.6 * breath), 0.0, math.radians(1.0 * math.sin(f * math.tau / 110.0)))
            root.keyframe_insert('location', frame=f)
            root.keyframe_insert('rotation_euler', frame=f)
            head_piv.rotation_euler = (math.radians(-1.2 * breath - 2.4 * gl1 - 1.5 * gl2),
                                       math.radians(1.6 * gl1 - 1.2 * gl2),
                                       math.radians(-4.5 * gl1 + 3.2 * gl2))
            head_piv.keyframe_insert('rotation_euler', frame=f)
            # Poised fork subtly lifts as if calmly contemplating his muffin top through the blasts
            fork_piv.rotation_euler = (math.radians(3.5 * math.sin(f * math.tau / 56.0) + 2.8 * gl1),
                                       math.radians(-1.5 * gl1), 0.0)
            fork_piv.keyframe_insert('rotation_euler', frame=f)
            # The office camera orbits from the back around to Pitt's right side.
            gang.frame_point(c,f,(0,.01,1.72),174-(f/59)*66,-2,310/scale,(x,top+4),zoom=310)
            pulse=max(0,1-abs(f-15)/3)+.55*max(0,1-abs(f-35)/3)
            lights['night window'].data.energy=12+150*pulse
            lights['night window'].data.keyframe_insert('energy',frame=f)
            lights['office softbox'].data.energy=8+24*pulse
            lights['office softbox'].data.keyframe_insert('energy',frame=f)
    elif shot == 3:
        # At the incoming glint his eyes fill the width under the shaded brow.
        c.camera.key(87,pos=(0,-.326,1.602),target=(0,-.01,1.610),zoom=62*320/36)
        c.camera.key(111,pos=(0,-.318,1.602),target=(0,-.01,1.610),zoom=62*320/36,ease='smooth')
        for f in range(87,112):
            t=(f-87)/24
            # Barely perceptible regal inhale & calm chin poise as the glint swells
            head_piv.rotation_euler = (math.radians(-1.8 * t * t * (3 - 2 * t)), math.radians(0.8 * math.sin(t * math.pi)), 0.0)
            head_piv.keyframe_insert('rotation_euler', frame=f)
            lights['night window'].data.energy=8+21*t*t
            lights['night window'].data.keyframe_insert('energy',frame=f)
            lights['night window'].data.color=(.38+.62*t,.55+.18*t,.61-.28*t)
            lights['night window'].data.keyframe_insert('color',frame=f)
    else:
        import gang
        from window_view import at
        blast_rows = [(135,182,84,91,3),(136,202,73,101,10),(139,208,73,103,16),
                      (143,207,87,99,23),(147,202,94,95,26)]
        for f in range(c.first,c.last+1):
            x,y,size,lean=at(blast_rows,f)
            _, _, _, lean_lag = at(blast_rows, max(c.first, f - 1.5))
            root.rotation_euler=(math.radians(lean*.55),math.radians(-lean*.90),math.radians(lean))
            root.keyframe_insert('rotation_euler',frame=f)
            # Head lags behind the blast recoil; fork hand stubbornly counter-stabilizes for the gag!
            lag_diff = lean - lean_lag
            head_piv.rotation_euler = (math.radians(-lag_diff * 0.9), math.radians(lag_diff * 0.7), math.radians(-lag_diff * 0.5))
            head_piv.keyframe_insert('rotation_euler', frame=f)
            fork_piv.rotation_euler = (math.radians(-lean * 0.35), math.radians(lean * 0.45), 0.0)
            fork_piv.keyframe_insert('rotation_euler', frame=f)
            bpy.context.view_layer.update()
            crown=root.matrix_world @ Vector((0,.01,1.72))
            gang.frame_point(c,f,crown,154,-1,310/(size*1.22),(x,y),zoom=310)
            lights['office softbox'].data.energy=1.8
            lights['night window'].data.energy=12 if f==135 else 180
            c.opacity(f,max(0,min(1,(144.5-f)/1.5)))
    c.notes['Pitt']={'source':'authored tools/cine/pitt.py','joke':'Pitt holds his fork over the muffin through the attack'}
    c.track('fork tip',lambda f:root.matrix_world @ Vector((.098,-.178,1.463)))
    c.track('plate',lambda f:(-.07,-.52,1.05))
