"""Elaine in the backlight, the tilted deck, and George looking into the crater."""

from gang import at_keys


def eruption(f, ff7, cut):
    import cv2
    import numpy as np

    a = ff7(f)
    y,x = np.mgrid[:224,:320].astype('float32')
    if f <= 722:
        # Sample the unobstructed sky above the rail. The clear top edge of
        # the opening surge carries its diagonal illumination behind her.
        stars = ff7(425)[:43]
        sky = cv2.remap(stars,x+(f-690)*1.55,y*.85+(f-690)*.32,
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        if f >= 701:
            return sky
        strip = ff7(min(683,f))[:15]
        light = cv2.remap(strip,x + y*.74,6 + np.sin(x*.033+y*.04)*5.4,
                          cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        # Fine particles lit by the same blast just before the reverse cut.
        specks = ff7(658)[:83,:110]
        grain = cv2.remap(specks,x*.83+(f-661)*3,y*.9-(f-661)*2,
                          cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype('float32')
        rays = np.clip(light+(grain-cv2.GaussianBlur(grain,(0,0),3))*.55,0,255)
        w = at_keys([(661,1),(680,1),(689,.91),(696,.32),(701,0)],f,smooth=False)
        return sky*(1-w)+rays*w
    if f >= 770:
        # The ridgeline and blast are fully exposed to the left of George.
        edge = at_keys([(770,137),(774,165),(781,186),(796,192)],f,smooth=False)
        sx = edge - 6 - np.mod(np.maximum(0,x-edge),max(27,edge-112))
        patch = cv2.remap(a,sx.astype('float32'),y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        mask = np.clip((x-edge+5)/8,0,1)[...,None]
        return a*(1-mask)+patch*mask
    # A moving mountain pass behind the physical deck and guardrail. This
    # clear sector belongs to the same crater, with snow above the frozen sea.
    ridge = ff7(774)[:, :151]
    horizon, tilt, scale = at_keys([
        (723, (-54, .09, 2.7)), (737,(-34,.20,2.5)),(748,(38,.23,2.15)),
        (757,(82,.18,1.85)),(766,(104,.18,1.55)),(769,(127,.13,1.35))
    ],f,smooth=False)
    sx = 85 + x/scale + (f-748)*.8
    sy = 131 + (y-horizon-tilt*x)/scale
    clean = cv2.remap(ridge,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    # Carry the real flare up the left side while the foreground falls into shadow.
    brightness = at_keys([(723,0),(744,0),(749,.56),(755,.08),
                          (761,.10),(765,.98),(769,.22)],f,smooth=False)
    amount = brightness*np.clip((295-x)/230,0,1)[...,None]
    return clean*(1-amount) + np.array([245,255,255])*amount


def glare(frame,f):
    import numpy as np

    rgba = np.zeros((224,320,4),'float32')
    if f <= 695:
        y,x = np.mgrid[:224,:320]
        # Soft streaks pass over hair and coat during the opening surge.
        level = at_keys([(661,.53),(668,.28),(674,.06),(683,.14),(695,0)],f,smooth=False)
        stripes = (.5+.5*np.cos((x+y*.72+f*4.2)*.073))**3
        rgba[...,:3] = (160,238,255)
        rgba[...,3] = level*(.14+.86*stripes)
    return rgba


def camera(c, elaine, george):
    from gang import frame_point

    # Elaine's head as seen from the underside at the peak of the flash, then
    # from the reverse angle at deck level as she lands. Keep her left hand
    # at her temple and George's shoulder contact from the authored performance.
    rows=[
        (661,(10,9,417,174,102,-19)), (671,(18,1,405,151,101,-11)),
        (680,(26,-9,285,102,83,16)), (686,(39,-18,227,77,74,38)),
        (695,(63,-37,204,98,91,29)), (704,(32,-30,200,211,118,-32)),
        (713,(36,-32,212,235,76,-52)), (722,(43,-27,224,229,75,-65)),
        (723,(-83,17,202,48,44,-8)), (730,(-83,15,189,55,66,-9)),
        (738,(-85,14,201,30,125,-8)), (748,(-99,13,237,11,158,-9)),
        (756,(-100,8,229,13,181,-7)), (761,(-103,8,232,20,196,-7)),
    ]
    reaction=[
        (762,(-96,4,235,118,83,6)), (769,(-96,2,240,171,84,4)),
        (775,(-90,2,262,209,97,0)), (781,(-96,0,300,219,100,0)),
        (796,(-104,-2,342,219,98,0)),
    ]
    for f in range(c.first,c.last+1):
        actor, keys = (elaine,rows) if f<=761 else (george,reaction)
        az,el,size,x,y,roll = at_keys(keys,f,smooth=False)
        head = actor.where(f,"head",.45)
        if f >= 723:
            head.x = .7 - head.x
        zoom = 650 if f >= 723 else 400
        frame_point(c,f,head,az,el,zoom/size,(x,y),zoom=zoom,roll=roll,ease="linear")
    # The actors, deck and distant flare rise and fall under the same light.
    for f,level in [(661,.91),(671,.77),(690,.86),(710,.64),(723,.87),
                    (753,.67),(764,.40),(771,.58),(796,.38)]:
        c.exposure(f,level)
