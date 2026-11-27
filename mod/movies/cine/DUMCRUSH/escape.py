"""Coherent bridge action: rolling wheels, planted steps, grip and release.

Elaine does all the work while Jerry remains blank; the disaster stays readable.
No trajectories are moved in screen space to cover the old characters.
"""
import math
import gang
import world
from common import Chair, seat_jerry, pusher, chair_up, light_day, PATH, TIP, JERRY3, TIFA3, world_at


def seated_feet(j,chair,first,last=None):
    for side,sign in (('L',1),('R',-1)):
        target=lambda f,sign=sign:chair.point(f,'foot')+chair_up(chair,f,sign*.11,.06,.08)
        j.reach('foot.'+side,first,target,hint=(sign*.1,-1,.1))
        if last is not None:
            j.reach('foot.'+side,last,target,hint=(sign*.1,-1,.1),weight=1)
            j.reach('foot.'+side,last+4,target,hint=(sign*.1,-1,.1),weight=0,ease='smooth')


def path(c):
    light_day(c)
    c.floor(z=0,size=80,strength=.43)
    chair=Chair(c);frames=list(range(150));distance=[];y=0;spin=0
    for f in frames:
        speed=.09 if f<54 else (.02 if f<62 else .20)
        y-=speed;distance.append(-y);spin+=math.degrees(speed/chair.props.HUB[2])
        shake=3*math.sin((f-54)/2)*math.exp(-(f-54)/10) if f>=54 else 0
        chair.key(f,(0,y,chair.props.SEAT[2]),pitch=shake,roll=shake*.4,spin=spin)
    j=seat_jerry(c,chair,frames,head_roll=lambda f:(8 if f<62 else 14)*math.sin(f/(5 if f<62 else 2.5)))
    seated_feet(j,chair,0)
    e=pusher(c,chair,frames,lambda f:'brace' if 54<=f<62 else 'push_a' if (f//(6 if f<54 else 3))%2==0 else 'push_b')
    # Foot targets are fixed in world space during each stance, then swing
    # forward; the bridge does not slide beneath a foot supporting her weight.
    first_y=e.place_keys.at(0)[1]
    stride=1.08
    for side,lead in (('L',0),('R',.5)):
        def foot(f,side=side,lead=lead):
            d=gang.at_keys(list(enumerate(distance)),f,smooth=False)-distance[0]
            phase=d/stride+lead;n=math.floor(phase);t=phase-n
            land=first_y-(n-lead)*stride-stride*.25
            if t<=.5:return ((.14 if side=='L' else -.14),land,.10)
            swing=(t-.5)*2;u=swing*swing*(3-2*swing)
            return ((.14 if side=='L' else -.14),land-stride*u,.10+.12*math.sin(math.pi*swing))
        e.reach('foot.'+side,0,foot,hint=(.12 if side=='L' else -.12,-1,.05))
    # The camera starts at the clinic, rounds the chair as Elaine accelerates,
    # then looks down the length of the walkway as they run away from it.
    gang.follow(c,PATH,point=lambda f:j.where(f,'head',.9))
    return chair,j,e


def close(c):
    light_day(c)
    chair=Chair(c);frames=list(range(150,180))
    for f in frames:
        t=(f-150)/29
        chair.key(f,(0,0,chair.props.SEAT[2]),pitch=6*t,roll=3*t,spin=0)
    j=seat_jerry(c,chair,frames,head_roll=lambda f:6+14*math.sin((f-150)/6))
    seated_feet(j,chair,150)
    e=pusher(c,chair,frames,lambda f:('brace',{'head':[('x',-10),('z',28 if f<166 else -18)],'neck':[('x',-6),('z',16 if f<166 else -12)]}))
    for side in ('L','R'):
        pt=e.where(150,'foot.'+side);target=(pt.x,pt.y,.10)
        e.reach('foot.'+side,150,target,hint=(.12 if side=='L' else -.12,-1,.05))
    for f in frames:
        t=(f-150)/29
        # The wheelchair moves down and across the picture as the camera rolls.
        gang.frame_point(c,f,j.where(f,'head',.6),29,10,1.39,(121-42*t,106+100*t),
                         zoom=300,roll=-6+17*t,ease='linear')
    return chair,j,e


def tip(c):
    light_day(c)
    c.lamp((0,-2,-5),330,(.21,1,.54),radius=3)
    chair=Chair(c);frames=list(range(180,225))
    for f in frames:
        t=max(0,f-190)
        chair.key(f,(0,-.055*t,chair.props.SEAT[2]-.006*t*t),pitch=6+min(155,t*t*.35),roll=3-t*.7,spin=t*22)
    seated=list(range(180,194))
    j=seat_jerry(c,chair,seated,head_roll=lambda f:9*math.sin(f/4))
    seated_feet(j,chair,180,last=193)
    e=pusher(c,chair,seated,lambda f:'brace')
    jb=j.place_keys.at(193);eb=e.place_keys.at(193)
    e.pivot=(0,0,.85)
    for f in range(194,225):
        t=f-193
        j.place(f,pos=(jb[0]+.014*t,jb[1]-.09*t,jb[2]+.05*t-.009*t*t),yaw=jb[3],pitch=jb[4]+3*t,roll=jb[5]+t,ease='linear')
        # Launch Elaine cleanly off to the left of the tipping chair in a forward tumble
        # instead of hovering upright behind Jerry's head in a T-pose at f199!
        e.place(f,pos=(eb[0]-.115*t,eb[1]-.045*t,eb[2]+.045*t-.011*t*t),yaw=-12*min(t,6),pitch=-11*t,roll=-9*t,ease='linear')
    j.pose(193,'slump');j.pose(201,'sink',ease='smooth')
    e.pose(193,'brace');e.pose(198,'thrown',ease='out')
    for hand,side in (('hand.L','handle.L'),('hand.R','handle.R')):
        e.reach(hand,193,chair.frame.at(side),hint=(.6 if hand.endswith('L') else -.6,.3,-.7),weight=1)
        e.reach(hand,197,chair.frame.at(side),hint=(.6 if hand.endswith('L') else -.6,.3,-.7),weight=0,ease='smooth')
        e.aim(hand,193,lambda f,side=side:chair.point(f,side)+chair_up(chair,f,0,-.10,-.03),weight=1)
        e.aim(hand,197,None,weight=0,ease='smooth')
    # Jerry's hands leave his lap along with the rest of him.
    for hand,sign in (('hand.L',1),('hand.R',-1)):
        target=lambda f,sign=sign:chair.point(f,'seat')+chair_up(chair,f,sign*.07,-.16,.14)
        j.reach(hand,193,target,hint=(sign*.6,.2,-.6),weight=1)
        j.reach(hand,197,target,hint=(sign*.6,.2,-.6),weight=0,ease='smooth')
    camera_marks=[(f,-az if f<=196 else az*(min(1,(f-196)/6)*2-1),el,size,px)
                  for f,az,el,size,px in TIP]
    gang.follow(c,camera_marks,point=lambda f:chair.point(f,'seat'))
    for actor,marks,start in ((e,TIFA3,195),(j,JERRY3,195)):
        # Keep the physical release continuous. Once airborne, match the depth
        # and the projected centre of each trajectory as it separates from the chair.
        from mathutils import Vector
        for f in range(start+1,225):
            u=min(1,(f-start)/5)
            px=gang.at_keys(marks,f,smooth=False)
            scale=gang.at_keys([(r[0],r[3]) for r in TIP],f,smooth=False)
            dest=Vector(world_at(c,f,px,300/scale))
            old=actor.place_keys.at(f)
            pivot=actor.where(f,'head',.55)
            pos=Vector(old[:3])+(dest-pivot)*(u*u*(3-2*u))
            actor.place(f,pos=pos,yaw=old[3],pitch=old[4],roll=old[5],ease='linear')
    for actor,name in ((j,'jerry'),(e,'elaine')):
        for bone in ('head','foot.L','foot.R'):
            c.track(name+' '+bone,lambda f,actor=actor,bone=bone:actor.where(f,bone))
    return chair,j,e


def sink(c):
    from common import world_at
    c.camera.key(225,pos=(0,0,0),target=(0,.0001,-10),zoom=300)
    j=gang.cast(c,'jerry',head='dazed');e=gang.cast(c,'elaine',head='neutral');chair=Chair(c)
    for actor in (j,e):actor.pivot=(0,0,.9)
    for f in range(225,301):
        t=f-225;u=t/75
        de=5.8+.12*t+.018*t*t;dj=7+.12*t+.018*t*t
        pe=world_at(c,225,(110+40*u,70+35*u),de)
        pj=world_at(c,225,(210-45*u,150-30*u),dj)
        e.place(f,pos=(pe[0],pe[1],pe[2]-.9),yaw=t*.5,pitch=128+t*1.1,roll=-44+t*.4,ease='linear')
        j.place(f,pos=(pj[0],pj[1],pj[2]-.9),yaw=-t*.4,pitch=105+t*1.2,roll=33-t*.3,ease='linear')
        chair.key(f,(pj[0]+.7,pj[1]+.2,pj[2]),yaw=t,pitch=165+t*3.5,roll=-21+t*1.2,spin=770+t*18)
    e.pose(225,'thrown');e.pose(244,'sink',ease='smooth');e.pose(300,'sink',head=[('x',16)])
    j.pose(225,'sink');j.pose(300,'sink')
    c.sun(az=0,el=80,strength=2,color=(.85,1,.9),angle=30);c.ambient(.5,(.55,1,.75))
    for f,o in ((246,1),(262,.8),(276,.5),(290,.22),(300,0)):c.opacity(f,o,ease='linear')
    mat=world.wood(c)
    for i in range(7):
        p=c.prop(world.plank,name=f'falling board {i}',mat=mat);p.size(225,(.55,.7,1))
        a=i*math.tau/7
        for f in (225,245,270,300):
            t=f-225;d=7+t*.16+t*t*.008
            p.key(f,pos=(math.cos(a)*(2+t*.012),math.sin(a)*(1.4+t*.012),-d),rot=(i*21+t*3,i*37+t*2,t*3+i*15),ease='linear')
    return chair,j,e
