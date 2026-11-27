"""The four passengers cross the lobby. Jerry is revealed at the scooter in shot two."""
import math

from common import Still, along, run, showroom, smooth_yaw
import disney
import gang

CUT = {
    "shot": 1, "frames": [0, 77], "plate": {"fn": "fleet:lobby"},
    "note": "Elaine, Susan, Kramer and George cross the illuminated floor in succession",
    "samples": 48,
}

# Centres of the footfalls in the source picture. Kramer takes the near crossing,
# at his own standing height; Susan passes upstage of him. Both ends continue
# past the film gate so neither a hand nor a shadow pops into existence.
CROSSINGS = {
    "elaine": [(0, (375, 229)), (8, (216, 209)), (12, (143, 198)),
               (20, (56, 184)), (28, (-14, 174)), (36, (-95, 166))],
    "susan": [(5, (358, 220)), (12, (267, 203)), (20, (196, 190)), (28, (136, 178)),
              (36, (96, 173)), (44, (69, 168)), (52, (46, 164)), (60, (23, 161)), (74, (-44, 156))],
    "kramer": [(7, (389, 239)), (14, (327, 234)), (20, (254, 228)), (28, (179, 222)),
               (36, (106, 216)), (44, (29, 210)), (55, (-68, 199))],
    "george": [(36, (410, 234)), (44, (283, 220)), (52, (170, 207)),
               (60, (81, 198)), (66, (42, 191)), (72, (0, 185)), (77, (-40, 180))],
}


def crossing(actor, path, gait, period, phase):
    """Solve a short stance on each measured path; interpolate the swing to the next footprint."""
    from mathutils import Vector

    ankle = actor.where(0, "foot.L")
    step_width, ankle_height = abs(ankle.x), ankle.z
    run(actor, path, range(78), gait=gait, period=period, phase=phase, bob=.028)
    for side, sign in (("L", 1), ("R", -1)):
        def footprint(frame, sign=sign):
            p, _ = along(path, frame)
            yaw = math.radians(smooth_yaw(path, frame))
            return Vector((p[0] + sign*step_width*math.cos(yaw),
                           p[1] + sign*step_width*math.sin(yaw), ankle_height))

        def contact(f, sign=sign, mark=footprint):
            cycles = f/period + phase - (0 if sign == 1 else .5)
            start = f - period*(cycles % 1)
            # The ankle is under the hip halfway through stance. Both contact
            # endpoints evaluate to the same footprint as the neighbouring span.
            u = max(0, (cycles % 1 - .32)/.68)
            a = mark(start + period*.16)
            b = mark(start + period*1.16)
            p = a.lerp(b, u*u*(3-2*u))
            p.z += (.16 if gait == "puff" else .21)*math.sin(math.pi*u)
            return p

        actor.reach("foot."+side, 0, contact, hint=(sign*.12, -1, .05))


def build(c):
    cam = Still(c, eye=1.24, zoom=300)
    for name, gait, period, phase in (("elaine", "run", 8, .0), ("susan", "trot", 7, .3),
                                      ("kramer", "run", 8, .6), ("george", "puff", 9, .1)):
        actor = gang.cast(c, name, head="gentle" if name == "susan" else "neutral")
        crossing(actor, cam.path(CROSSINGS[name]), gait, period, phase)
        # Distinct Disney run energy per character (legs stay locked to exact measured footprints!)
        style = name if name in disney.WALK_STYLES else "natural"
        disney.overlap(actor, "snappy", scale=0.75, exclude=("legs",))
        disney.walk_layer(actor, 0, 77, speed=1.0 / period, style=style,
                          amp=0.65 if name == "kramer" else (0.55 if name == "george" else 0.45),
                          arms=0.15, legs=0.0, torso=0.65, fade=0.0, phase0=phase * math.tau)
    showroom(c, key=(55, 44, 1.35), fill=.26)
