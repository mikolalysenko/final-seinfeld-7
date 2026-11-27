"""Mobility scooter and overloaded courtesy golf cart, with physical rider contact points."""
from geometry import Mesh, label, wheel
import math


def scooter(c):
    m = Mesh(c)
    red = m.material("burgundy scooter enamel", (.32, .018, .035), roughness=.3, metallic=.3)
    metal = m.material("chrome", (.48, .53, .57), roughness=.25, metallic=.85)
    black = m.material("seat leather", (.016, .02, .025), roughness=.8)
    cream = m.material("old ivory", (.92, .79, .49), roughness=.55)
    m.box((0, .02, .29), (.68, 1.45, .17), red, .06)
    m.box((0, -.27, .455), (.56, .72, .17), black, .01)
    # The moulded battery shroud tapers into the tail above the rear axle.
    m.ball((0, .44, .46), (.35, .29, .185), red)
    m.box((0, .43, .415), (.57, .42, .14), black, .045)
    m.tube((0, .24, .4), (0, .24, .87), .075, metal)
    m.box((0, .2, .88), (.57, .55, .15), black, .06)
    m.box((0, .46, 1.16), (.57, .14, .57), black, .05)
    for sign in (-1, 1):
        m.tube((sign*.33, .3, .73), (sign*.33, .3, 1.09), .025, metal)
        m.box((sign*.33, .13, 1.1), (.09, .43, .07), black, .025)
    m.tube((0, -.62, .3), (0, -.25, 1.22), .055, red)
    m.box((0, -.25, 1.23), (.29, .17, .09), cream, .03)
    m.tube((-.32, -.25, 1.22), (.32, -.25, 1.22), .025, metal)
    for sign in (-1, 1):
        m.tube((sign*.20, -.25, 1.22), (sign*.34, -.25, 1.22), .037, black)
    # A wire shopping basket, already occupied by one outrageously small grocery bag.
    for z in (.86, 1.0, 1.14):
        for y in (-.79, -1.03):
            m.tube((-.26, y, z), (.26, y, z), .01, metal)
        for x in (-.26, .26):
            m.tube((x, -.79, z), (x, -1.03, z), .01, metal)
    for x in (-.26, -.13, 0, .13, .26):
        m.tube((x, -1.03, .86), (x, -1.03, 1.14), .009, metal)
    m.box((0, -.9, 1.0), (.24, .18, .27), cream, .015)
    headlamp = m.material("scooter headlamp", (.85, .83, .64), emission=(1, .94, .76), strength=2.5)
    m.tube((0, -.61, .61), (0, -.76, .61), .095, metal)
    m.ball((0, -.76, .61), (.084, .025, .084), headlamp)
    for x in (-.24, .24):
        m.tube((x, -.74, .44), (x, -.91, .86), .015, metal)
    for x in (-.32, .32):
        m.tube((x, -.57, .22), (x*.72, -.49, .55), .029, metal)
        m.tube((x, .51, .22), (x*.70, .37, .48), .032, black)
        m.ball((x, .51, .405), (.085, .21, .063), red)
    m.tube((-.32,.51,.22),(.32,.51,.22),.052,metal)
    m.tube((-.21,.49,.25),(.13,.49,.25),.101,black)
    for k in range(8):
        x=-.205+.039*k
        m.tube((x,.49,.25),(x+.012,.49,.25),.108,metal,segments=24)
    m.tube((-.24,.29,.22),(-.24,.51,.22),.032,black)
    for sign in (-1,1):
        for y in (.05,.24):
            m.tube((sign*.341,y,.32),(sign*.35,y,.32),.018,metal,segments=6)
    tail = m.material("rear lamp", (.49, .012, .008), emission=(.98, .035, .018), strength=1.7)
    m.ball((0, .683, .49), (.198, .051, .055), black)
    m.ball((0, .699, .49), (.176, .045, .041), tail)
    for x in (-.12, -.06, 0, .06, .12):
        m.tube((x,.729,.469), (x,.729,.512), .0035, red, segments=6)
    for y in (-.51, -.39, -.27, -.15, -.03, .09):
        m.box((0, y, .545), (.54, .023, .011), black, .004)
    root = m.object("Jerry's mobility scooter")
    wheels = [wheel(c, root, (s*.32, y, .22), .22, .11) for s in (-1, 1) for y in (-.57, .51)]
    root["wheel_names"] = [w.name for w in wheels]
    return root, {"seat": (0, .2, .99), "hand.L": (.28, -.16, 1.325), "hand.R": (-.28, -.16, 1.325),
                  "foot.L": (.17, -.06, .65), "foot.R": (-.17, -.06, .65)}


def muffin(c, m, p, paper, cake):
    x, y, z = p
    m.tube((x, y, z), (x, y, z+.14), .075, paper, radius2=.1, segments=10)
    m.ball((x, y, z+.15), (.13, .13, .085), cake)


def cart(c):
    m = Mesh(c)
    teal = m.material("bakery teal", (.018, .2, .19), roughness=.38, metallic=.25)
    cream = m.material("bakery cream", (.92, .8, .53), roughness=.65)
    black = m.material("dark padded seat", (.035, .046, .045), roughness=.9)
    steel = m.material("brushed steel", (.36, .4, .42), metallic=.7)
    wood = m.material("bread crates", (.38, .16, .055), roughness=.85)
    cake = m.material("golden muffin tops", (.66, .31, .055), roughness=.9)
    lamp = m.material("headlights", (1, .82, .4), emission=(1, .7, .25), strength=2)
    m.box((0, .1, .44), (1.65, 2.8, .23), teal, .06)
    m.box((0, -1.2, .69), (1.6, .35, .52), cream, .06)
    m.box((0, -1.39, .43), (1.83, .12, .13), steel, .03)
    for s in (-1, 1):
        m.ball((s*.59, -1.39, .77), (.13, .045, .12), lamp)
        m.tube((s*.78, -.72, .6), (s*.78, -.72, 2.22), .032, steel)
        m.tube((s*.78, .32, .6), (s*.78, .32, 2.22), .032, steel)
        m.box((s*.84, .24, .31), (.18, 1.93, .07), steel, .025)
        m.box((s*.85, .24, .352), (.155, 1.83, .018), black, .006)
        m.box((s*.82, .92, .82), (.08, 1.13, .62), teal, .02)
    m.box((0, -.12, .85), (1.43, .66, .14), black, .045)
    m.box((0, .2, 1.1), (1.43, .13, .55), black, .04)
    m.box((0, .91, .81), (1.42, .62, .14), wood, .015)
    m.box((0, 1.48, .81), (1.64, .08, .62), teal, .025)
    m.tube((.14, -.35, 1.04), (.73, -.35, 1.04), .027, steel)
    # Open roof keeps every passenger readable; striped canvas never hides their faces.
    m.box((0, -.18, 2.25), (1.91, 1.56, .09), cream, .025)
    for i in range(9):
        if i % 2 == 0:
            m.box((-.84+i*.21, -.18, 2.303), (.20, 1.5, .012), teal)
        m.box((-.84+i*.21, -.96, 2.18), (.20, .04, .16), teal if i % 2 == 0 else cream)
    # A half-height screen leaves the faces visible; the two windscreen posts
    # and round kerb-side mirror give the low driver close-up its depth.
    glass = m.material("laminated windscreen", (.26,.34,.37), roughness=.12, metallic=.12, alpha=.08)
    m.box((0, -.728, 1.27), (1.50, .017, .55), glass)
    m.box((0, -.733, 1.00), (1.54, .034, .036), steel)
    m.tube((-.78,-.72,1.1), (-.956,-.8,1.36), .014, steel)
    m.ball((-.956,-.8,1.36), (.106,.032,.091), steel)
    # Steering column and small wheel. Hand contacts sit on the actual ring.
    m.tube((-.43, -.8, .61), (-.43, -.48, 1.25), .035, steel)
    for k in range(20):
        a, b = 2*math.pi*k/20, 2*math.pi*(k+1)/20
        m.tube((-.43+.21*math.cos(a), -.48+.1*math.sin(a), 1.25+.16*math.sin(a)),
               (-.43+.21*math.cos(b), -.48+.1*math.sin(b), 1.25+.16*math.sin(b)), .023, black, segments=8)
    for angle in (0, 2.35, 3.94):
        m.tube((-.43, -.48, 1.25),
               (-.43+.21*math.cos(angle), -.48+.1*math.sin(angle), 1.25+.16*math.sin(angle)), .014, steel)
    # The payload has taken almost every available square inch.
    for x in (-.56, .56):
        for y in (1.48,):
            m.box((x, y, .96), (.4, .46, .19), wood, .01)
            for dx in (-.1, .1):
                for dy in (-.1, .1):
                    muffin(c, m, (x+dx, y+dy, 1.06), cream, cake)
    for x, y, z, w, h in ((-.52, 1.59, 1.28, .44, .35), (.52, 1.57, 1.32, .48, .4),
                           (.52, 1.57, 1.68, .4, .31), (-.52, 1.59, 1.6, .35, .26)):
        m.box((x, y, z), (w, .52, h), wood if x < 0 else cream, .04)
        for dx in (-w*.28, w*.28):
            m.box((x+dx, y-.265, z), (.035, .015, h*.9), black)
        m.tube((x-.07, y, z+h/2+.04), (x+.07, y, z+h/2+.04), .02, black)
    m.tube((.76, 1.06, .62), (.91, 1.3, 1.47), .15, black, radius2=.17)
    for dx, dy in ((0, 0), (.08, .04), (-.06, -.04)):
        m.tube((.91+dx, 1.3+dy, 1.3), (.99+dx, 1.46+dy, 2.15), .012, steel)
        m.box((1.03+dx, 1.46+dy, 2.15), (.16, .055, .065), steel, .015)
    # Both men grip the same rail on the rear of the front bench.
    for x in (-.69, .69):
        m.tube((x, .27, .76), (x, .47, 1.06), .026, steel)
    m.tube((-.69, .47, 1.06), (.69, .47, 1.06), .032, black)
    # The placard is on the outside of the cargo rack, clear of its overhang.
    for x in (-.57, .57):
        m.tube((x, 1.46, .55), (x, 1.91, .89), .024, steel)
    m.box((0, 1.906, .88), (1.38, .043, .30), cream, .015)
    m.box((0, 1.933, .88), (1.33, .018, .25), teal, .01)
    root = m.object("overloaded courtesy golf cart")
    label(c, "VANDELAY", (0, -1.407, .85), .14, m.mats[teal], parent=root)
    label(c, "COURTESY", (0, -1.41, .66), .20, m.mats[teal], parent=root)
    label(c, "MAX 2 PERSONS", (0, 1.945, .88), .153, m.mats[cream], rot=(90, 0, 180), parent=root)
    wheels = [wheel(c, root, (s*.84, y, .32), .32, .18) for s in (-1, 1) for y in (-.88, 1.02)]
    root["wheel_names"] = [w.name for w in wheels]
    return root, {"susan": (-.43, -.14, .96), "elaine": (.43, -.14, .96), "george": (-.36, .88, .94), "kramer": (.36, .88, .94),
                  "susan.L": (-.22, -.44, 1.35), "susan.R": (-.64, -.44, 1.35)}
