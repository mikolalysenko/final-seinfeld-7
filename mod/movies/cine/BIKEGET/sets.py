"""A coherent Vandelay showroom, service ramp and elevated road, all lit with the cast."""
import random



def sky(f, ff7, cut):
    import numpy as np
    out = np.zeros((224, 320, 3), dtype=np.float32)
    for y in range(224):
        out[y, :, :] = (7+y*.03, 12+y*.045, 23+y*.08)
    return out


def build(c, kind="showroom"):
    from geometry import Mesh, label
    m = Mesh(c)
    floor = m.material("slate tiles", (.09, .13, .15), roughness=.45, metallic=.15)
    dark = m.material("tower blue walls", (.025, .055, .075), roughness=.6)
    silver = m.material("brushed wall metal", (.23, .29, .31), metallic=.5, roughness=.4)
    gold = m.material("Vandelay brass", (.5, .28, .075), metallic=.65)
    white = m.material("warm signage", (.8, .75, .55), emission=(.9, .72, .34), strength=.5)
    cyan = m.material("strip lights", (.14, .66, .75), emission=(.12, .75, 1), strength=2)
    if kind == "showroom":
        m.box((0, -6, -.16), (23, 55, .3), floor)
        for x in range(-10, 11, 2):
            m.box((x, -6, -.003), (.012, 52, .008), silver)
        for y in range(-30, 20, 2):
            m.box((0, y, -.003), (22, .012, .008), silver)
        for x in (-9, 9):
            m.box((x, -6, 3.3), (.4, 55, 6.6), dark)
            for y in range(-28, 18, 5):
                m.box((x*.98, y, 2.4), (.6, .7, 4.8), silver, .05)
                m.box((x*.94, y, 2.4), (.08, .23, 4.0), cyan)
        m.box((0, 8, 3.4), (18, .4, 6.8), dark)
        m.box((0, 7.75, 3.4), (10.5, .12, 1.6), gold, .03)
        label(c, "VANDELAY", (0, 7.66, 3.65), .65, m.mats[white])
        label(c, "MOBILITY • IMPORTS • EXPORTS", (0, 7.65, 3.0), .22, m.mats[white])
        for x in (-6, 6):
            m.box((x, 3, .14), (2.8, 3, .28), silver, .06)
            m.box((x, 3, .3), (2.6, 2.8, .04), dark)
            m.tube((x, 3, .32), (x, 3, 1.15), .17, gold)
            m.ball((x, 3, 1.4), (.4, .4, .34), gold)
        for x in (-5, 5):
            c.lamp((x, -3, 5), 750, (1, .82, .57), radius=2)
    elif kind == "tunnel":
        m.box((0, -35, -.17), (20, 110, .32), floor)
        for x in (-10, 10):
            m.box((x, -35, 2.7), (.4, 110, 5.4), dark)
            m.box((x*.97, -35, .75), (.12, 110, .22), gold)
        for y in range(-85, 22, 5):
            for x in (-9.6, 9.6):
                m.box((x, y, 2.6), (.32, .4, 5.2), silver)
                m.box((x*.97, y, 2.7), (.08, .45, 1.5), cyan)
            m.box((0, y, 5.0), (19, .23, .1), cyan)
            m.box((0, y, -.001), (.14, 1.8, .012), white)
        label(c, "EXIT", (0, -14, 3.8), .7, m.mats[white], rot=(90, 0, 180))
    else:
        road = m.material("wet asphalt", (.035, .045, .055), roughness=.55)
        window = m.material("city windows", (.21, .35, .44), emission=(.25, .46, .63), strength=.8)
        m.box((0, -45, -.23), (15, 150, .44), road)
        for x in (-7, 7):
            m.box((x, -45, .48), (.3, 150, .9), silver, .04)
            for y in range(-110, 25, 8):
                m.tube((x, y, .5), (x, y, 5), .065, silver)
                m.tube((x, y, 5), (x*.8, y, 5), .055, silver)
                m.box((x*.8, y, 4.94), (.7, .4, .07), cyan)
        for y in range(-115, 30, 4):
            for x in (-2.3, 2.3):
                m.box((x, y, .001), (.12, 1.8, .01), white)
        rng = random.Random(357)
        for side in (-1, 1):
            for y in range(-110, 40, 9):
                x, h = side*rng.uniform(12, 22), rng.uniform(5, 19)
                m.box((x, y, h/2-3), (6, 6, h), dark)
                for z in range(0, int(h)-3, 2):
                    for yy in (-2, 0, 2):
                        if rng.random() > .25:
                            m.box((x-side*3.01, y+yy, z), (.02, .75, .8), window)
    m.object("Vandelay " + kind)
    c.sun(az=-35, el=50, strength=2.3, color=(.75, .86, 1), angle=15)
    c.sun(az=135, el=25, strength=1.6, color=(1, .68, .35), angle=20)
    c.ambient(.45, (.44, .57, .7))
