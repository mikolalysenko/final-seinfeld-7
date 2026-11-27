"""Fifteen shots of one escape, staged without any original vehicle or character pixels.

All five riders are placed from the same vehicle matrix as their seat, hands and feet.
Cuts change camera coverage, never the dimensions or identity of a vehicle.
"""
import math

from mathutils import Vector

import disney
import gang


def seat(actor, vehicle, name, first, last, hands, feet, head=None):
    """The hip pivot stays in the cushion, including pitch, yaw, suspension bounce, and real
    inertial ride physics (acceleration, braking, cornering lean, bump rebound) before IK."""
    scooter_rider = actor.name == "jerry"
    style = actor.name if actor.name in disney.STYLES else "natural"
    for f in range(first, last + 1):
        turn = head(f) if head else 0
        pitch = math.degrees(vehicle.matrix(f).to_euler("YXZ").x)
        # Athletic forward crouch on the scooter (not a bolt-upright wooden peg!), relaxed ride in cart
        base_lean = 7.5 if scooter_rider else 4.0
        brace = max(-.5 if scooter_rider else -1.0, min(7.0, -pitch * .35))
        actor.pose(f, "sit",
                   spine=[("x", base_lean + brace)],
                   chest=[("x", (3.0 if scooter_rider else 0.5) + brace * 0.25)],
                   neck=[("x", -5.0 - brace * 0.2), ("z", turn * 0.32)],
                   head=[("z", turn * 0.68), ("x", (-2.0 if scooter_rider else 0.0) + brace * 0.35),
                         ("y", -turn * 0.15)],
                   hand=[("x", 90 if scooter_rider else 0)],
                   fingers=[("y", 70 if scooter_rider else 26)], ease="linear")
        # Measure the unplaced hips, without inheriting the previous frame's tilt.
        actor.place(f, pos=(0, 0, 0), yaw=0, pitch=0, roll=0)
        hip = actor.where(f, "hips", 0)
        matrix = vehicle.matrix(f)
        xyz = matrix @ (Vector(vehicle.points[name]) - hip)
        euler = matrix.to_euler("YXZ")
        actor.place(f, pos=xyz, yaw=math.degrees(euler.z), pitch=math.degrees(euler.x), roll=math.degrees(euler.y), ease="linear")
    # Pre-IK natural breathing, overlapping head/torso lag, and vehicle inertia (hands & feet keep <0.015 m contact!)
    disney.overlap(actor, "snappy", scale=0.70, exclude=("arms", "legs"))
    disney.alive(actor, first, last, style=style, amp=0.45 if scooter_rider else 0.50,
                 arms=0.0, hips=0.0, seed=sum(ord(ch) for ch in actor.name) % 17)
    disney.ride_physics(actor, vehicle.matrix, first, last,
                        amp=0.35 if scooter_rider else 0.38, head=1.25, arms=0.0,
                        max_pitch=3.5 if scooter_rider else 4.5,
                        max_roll=5.0 if scooter_rider else 5.5,
                        max_bob=0.0025 if scooter_rider else 0.0035)
    for side, x in (("L", 1), ("R", -1)):
        actor.reach("hand."+side, first, vehicle.at(hands[side]), hint=(x*.8, .25, -.15))
        actor.reach("foot."+side, first, vehicle.at(feet[side]), hint=(x*.5, -1, .1))
        # Hand and shoe orientations travel in vehicle space too. A world-space
        # offset twists the wrists backwards on the reverse angle of the stairs.
        def aimed(point, offset):
            local = vehicle.points[point] if isinstance(point, str) else point
            return lambda f: vehicle.point(f, Vector(local) + Vector(offset))

        actor.aim("hand."+side, first, aimed(hands[side], (0, -.15, -.02) if scooter_rider else (0, -.06, -.15)))
        actor.aim("foot."+side, first, aimed(feet[side], (0, -.2, -.06)))
        actor.stage.track(actor.name+" "+side+" wrist", lambda f, a=actor, side=side: a.where(f, "hand."+side))
        actor.stage.track(actor.name+" "+side+" grip", vehicle.at(hands[side]))
        actor.stage.track(actor.name+" "+side+" ankle", lambda f, a=actor, side=side: a.where(f, "foot."+side))
        actor.stage.track(actor.name+" "+side+" footrest", vehicle.at(feet[side]))
        for f in range(first, last+1):
            for bone, target in (("hand."+side, hands[side]), ("foot."+side, feet[side])):
                error = (actor.where(f, bone)-vehicle.point(f, target)).length
                if error > .015:
                    raise ValueError(f"{actor.name} {bone} f{f}: contact out of reach by {error:.3f} m")


def _reaction_curve(f, first, last, peak_frac=0.45):
    """Asymmetric Disney glance: brisk anticipation-snapped turn, brief moving hold, cushioned settle."""
    u = max(0.0, min(1.0, (f - first) / max(last - first, 1.0)))
    if u < peak_frac:
        v = u / peak_frac
        # Quick acceleration with slight overshoot at peak
        return 1.12 * (1.0 - (1.0 - v) ** 3)
    v = (u - peak_frac) / max(1.0 - peak_frac, 1e-4)
    return 1.12 * (1.0 - v * v * (3.0 - 2.0 * v))


def rider(c, scooter, first, last, shot, actor=None):
    jerry = actor or gang.cast(c, "jerry", head="neutral")
    seat(jerry, scooter, "seat", first, last, {s: "hand."+s for s in ("L", "R")},
         {s: "foot."+s for s in ("L", "R")},
         head=lambda f: 22 * _reaction_curve(f, first, last, 0.42) if shot in (2, 4, 11) else 0)
    return jerry


def occupants(c, scooter, cart, first, last, shot):
    rider(c, scooter, first, last, shot)
    passengers(c, cart, first, last, shot)


def passengers(c, cart, first, last, shot):
    susan = gang.cast(c, "susan", head="gentle")
    elaine = gang.cast(c, "elaine", head="neutral")
    george = gang.cast(c, "george", head="neutral")
    seat(susan, cart, "susan", first, last, {s: "susan."+s for s in ("L", "R")},
         {"L": (-.29, -.47, .62), "R": (-.57, -.47, .62)},
         head=lambda f: -25 * _reaction_curve(f, first, last, 0.44) if shot == 10 else -4)
    seat(elaine, cart, "elaine", first, last, {"L": (.64, -.31, 1.14), "R": (.17, -.31, 1.14)},
         {"L": (.58, -.47, .62), "R": (.28, -.47, .62)},
         head=lambda f: -12 - 28 * _reaction_curve(f, first + 2, last, 0.40) if shot == 10 else 6 * math.sin(f * .07))
    for name, x, actor in (("george", -.36, george), ("kramer", .36, gang.cast(c, "kramer", head="neutral"))):
        # The rear bench has two seats. Kramer leans over the rail in the showroom
        # as George tries to keep the last crate of muffin tops from sliding off.
        seat(actor, cart, name, first, last,
             {"L": (x+.24, .54, 1.17), "R": (x-.24, .54, 1.17)},
             {"L": (x+.16, .44, .63), "R": (x-.16, .44, .63)},
             head=lambda f, x=x: (34 if shot == 5 else 16) * math.sin((f - first) * .075 + 2 * x))
