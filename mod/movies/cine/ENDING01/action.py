"""One fall, one steady gaze. The camera and light belong to the same 3D scene."""
import math

import gang
import world


def jerry(c):
    a=gang.cast(c,'jerry',head='neutral')
    a.pivot=(0,0,.88)
    return a


def fall(c):
    world.setup(c);world.wisps(c,0,180);world.mail(c,0,180)
    a=jerry(c)
    # Tumble around the torso, not around the feet. The camera comes close,
    # then lets him shrink into the vortex, following the original rhythm.
    for f in range(181):
        t=f/180
        a.place(f,pos=(.18*math.sin(t*math.tau),t*21+160*world.smooth((f-150)/30),0),pitch=gang.at_keys([(0,-65),(45,-25),(75,5),(110,65),(140,140),(180,210)],f),roll=gang.at_keys([(0,50),(64,15),(110,-30),(150,-90),(180,-120)],f),yaw=-12+35*t,ease='linear')
        a.pose(f,'adrift',head=[('x',7+3*math.sin(f*.05))])
        d=gang.at_keys([(0,7),(45,5),(67,2.5),(104,2.7),(134,8),(180,27)],f)
        at=a.where(f,'chest',.4)
        blend=world.smooth((f-150)/30)
        eye=tuple(v*(1-blend)+q*blend for v,q in zip((at.x+.4,at.y-d,at.z+.22),(0,-6,1.15)))
        target=tuple(v*(1-blend)+q*blend for v,q in zip(at,(0,90,.85)))
        c.camera.key(f,pos=eye,target=target,zoom=270,roll=8*math.sin(f*.025)*(1-blend),ease='linear')
    c.flash(0,.2);c.flash(57,.05);c.flash(78,.32);c.flash(108,.04);c.flash(180,0)


def vortex(c):
    world.setup(c);world.wisps(c,181,310,teal=False,count=56)
    for f in range(181,311):
        t=(f-181)/129
        c.camera.key(f,pos=(.3*math.sin(t*4),-6+t*55,.85+.3*math.cos(t*4)),target=(0,90,.85),zoom=270,roll=t*100,ease='linear')
    c.flash(181,0);c.flash(275,.04);c.flash(299,1);c.flash(310,1)


def rock(c,returning=False):
    world.setup(c)
    world.stone_tunnel(c,c.first,c.last,start=0,end=130 if not returning else 50)
    c.flash(c.first,1)
    c.flash(c.first+9,0)
    c.flash(c.last-12,0)
    c.flash(c.last,1 if returning else .05)
    if returning: world.wisps(c,c.first,c.last,teal=True,count=30)


def cosmos(c):
    world.setup(c);world.stars(c,c.first,c.last,far=225)
    stream=world.wisps(c,c.first,c.last,teal=True,count=22,fade=(470,540))
    stream.location.y=140
    # The view glides through the stars before the Lifestream gathers again.
    for f in range(c.first-1,c.last+2):
        c.camera.key(f,**world.outbound_camera(f),ease='linear')
    c.camera.bake([c.first-1,c.last+1])
    c.flash(c.first,.05);c.flash(c.first+7,0);c.flash(c.last-17,0);c.flash(c.last,1)


def resolve(c,final=False):
    world.setup(c);world.wisps(c,c.first,c.last,count=56)
    a=jerry(c)
    for f in range(c.first,c.last+1):
        t=world.smooth((f-682)/63) if not final else 1
        a.place(f,pos=(0,0,0),pitch=130*(1-t),roll=24*(1-t),yaw=-8*(1-t),ease='linear')
    a.pose(c.first,'steady' if final else 'adrift')
    if not final:
        a.pose(718,'adrift')
        a.pose(748,'steady',ease='smooth')
        a.pose(768,'steady')
    for f in range(c.first,c.last+1):
        at=a.where(f,'head',local=a.face(0,0,-.015))
        d=gang.at_keys([(682,3.4),(704,2.0),(731,.95),(768,.82)],f) if not final else .82-.03*(f-822)/29
        c.camera.key(f,pos=(at.x+.035,at.y-d,at.z+.03),target=at,zoom=270,roll=0,ease='linear')
    if not final:
        c.flash(682,1);c.flash(695,0)
    else:
        c.flash(822,0)


def postal_props(c,a):
    import courier_props
    courier_props.attach(c,a)


def newman(c,close=False):
    world.setup(c);world.floor(c)
    a=gang.cast(c,'newman',head='calm')
    import uniform
    uniform.dress(a)
    a.place(c.first,pos=(0,0,0),yaw=0)
    a.pose(c.first,'stand',head=[('x',-3)],chest=[('x',0)])
    postal_props(c,a)
    if close:
        at=a.where(c.first,'head',local=a.face(0,0,.015))
        c.camera.key(c.first,pos=(at.x-.035,at.y-.82,at.z+.12),target=at,zoom=270)
        c.camera.key(c.last,pos=(at.x-.03,at.y-.79,at.z+.10),target=at,zoom=270,ease='linear')
        c.lamp((-.8,-1.2,2.3),energy=38,color=(.83,.89,1),radius=.65)
    else:
        c.camera.key(c.first,pos=(0,-7.5,4.1),target=(0,0,.8),zoom=270)
        c.camera.key(c.last,pos=(0,-3.2,2.5),target=(0,0,1.0),zoom=270,ease='linear')
