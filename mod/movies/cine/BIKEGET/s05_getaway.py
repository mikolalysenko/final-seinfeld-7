"""On the showroom turntable the passengers climb aboard; Kramer catches the last seat."""
import math

import gang
from mathutils import Vector
from common import REAR
from contact import ground
from sequence import passengers, rider
from route import key_path
import vehicles

CUT = {"shot": 5, "frames": [256, 359], "note": "Boarding the courtesy cart on the vehicle turntable",
       "plate": {"fn": "podium:empty"}, "samples": 48}


def board(actor, cart, arrives, sits, side, gait):
    """Approach beside the cart, turn INWARD toward the seat, grab the canopy upright, step/vault
    cleanly over the side sill (clear of the rear crates and golf bag), and settle smoothly into
    the cushion with continuous IK blending (zero snaps or teleports)."""
    seat = Vector(cart.points[actor.name])
    rear = seat.y > 0
    kramer = actor.name == "kramer"
    # Stand clear outside the wheels, rear crates and Kramer's golf bag (y=+1.06..+1.46).
    # Rear passengers board through the open-sky gap behind the canopy roof (y=+0.60) and in front
    # of the golf bag (y=+1.06), so Kramer clears both the canopy edge and the golf bag cleanly!
    outer_x = side * (1.28 if rear else 1.22)
    outer_y = 0.70 if kramer else (0.76 if rear else seat.y + 0.04)
    outer = Vector((outer_x, outer_y, 0.0))
    pace = 0.21 if kramer else (0.145 if rear else 0.13)
    first = 256
    target_pose = actor.pose_keys.at(sits)

    # Replace seated IK tracks with continuous smooth ramps (NEVER "hold" between two different
    # targets, which froze limbs on the upright/running board until sits-1 and teleported at sits!).
    blend_in = sits - 6
    for track in (*actor.reaches.values(), *actor.aims.values()):
        target, hint, _ = track.at(sits)
        track.keys.clear()
        track.key(first, (target, hint, 0.0), "linear")
        track.key(blend_in, (target, hint, 0.0), "linear")
        track.key(sits, (target, hint, 1.0), "smooth")

    # Inner/leading hand grasps the nearest canopy upright as they step up, then releases smoothly
    # toward their seated grip before landing in the cushion.
    near = "R" if side > 0 else "L"
    far = "L" if side > 0 else "R"
    far_sign = 1.0 if far == "L" else -1.0
    hand = "hand." + near
    upright = (side * 0.78, 0.32 if rear else -0.72, 1.28 if kramer else (1.24 if rear else 1.22))
    grab_pt = cart.at(upright)
    grab_hint = Vector((side * 0.45, -0.25, -0.45))
    h_track = actor.reaches[hand]
    seated_target, seated_hint, _ = h_track.at(sits)
    h_track.keys.clear()
    h_track.key(first, (grab_pt, grab_hint, 0.0), "linear")
    h_track.key(arrives - 4, (grab_pt, grab_hint, 0.0), "linear")
    h_track.key(arrives + 1, (grab_pt, grab_hint, 0.92), "smooth")
    h_track.key(arrives + 5, (grab_pt, grab_hint, 0.92), "smooth")
    h_track.key(sits - 4, (seated_target, seated_hint, 0.50), "smooth")
    h_track.key(sits, (seated_target, seated_hint, 1.0), "smooth")

    # Discard the seated poses during approach/climb so the stride flows seamlessly into the seat.
    actor.pose_keys.keys = [k for k in actor.pose_keys.keys if k[0] >= sits]
    span = sits - arrives
    hop_h = 0.34 if kramer else (0.36 if rear else 0.24)
    peak_turn = 58.0 if kramer else (52.0 if rear else 56.0)
    decel_span = 6.0
    for f in range(first, sits):
        t = max(0.0, (f - arrives) / span)
        s = t * t * (3.0 - 2.0 * t)
        rest = cart.matrix(f).inverted() @ Vector(actor.place_keys.at(f)[:3])
        outside = outer.copy()
        # Smoothly decelerate into the boarding point over the last 6 frames before `arrives`
        # so root velocity has zero kink at `arrives`.
        rem = max(0.0, arrives - f)
        eff_rem = (0.5 * rem * rem / decel_span) if rem < decel_span else (rem - 0.5 * decel_span)
        outside.y += eff_rem * pace
        # Keep the approach outside the rear overhang/golf bag before curving smoothly inward at `arrives`
        if rear and rem > 0:
            outside.x += side * 0.10 * min(1.0, rem / 8.0)
        # Once the passenger grabs the canopy upright at `arrives`, travel WITH the moving cart
        # (so Kramer's vault stays cleanly inside the open side rail instead of drifting back into the golf bag!).
        anchor = cart.matrix(f if f >= arrives else arrives)
        p = (anchor @ outside).lerp(cart.matrix(f) @ rest, s)
        # C1 vertical vault/step arc (zero launch/landing velocity kinks at t=0 and t=1)
        p.z += hop_h * (math.sin(math.pi * t) ** 2)
        # Turn INWARD toward the seat (-side: right for +x riders, left for -x riders), C1 at both ends!
        u_turn = t ** 0.85 if t > 0.0 else 0.0
        heading = -76.0 - side * peak_turn * (math.sin(math.pi * u_turn) ** 2)
        actor.place(f, pos=p, yaw=heading, ease="linear")

    # Natural approach gait cadence (spline-eased, with breathing room before the anticipation crouch)
    pose_names = [gait + "_l", gait + "_fl", gait + "_r", gait + "_fr"]
    step_f = 3 if gait in ("run", "trot") else 4
    for j, f in enumerate(range(first, arrives - 5, step_f)):
        actor.pose(f, pose_names[j % 4], ease="spline" if j else None)

    # Keep the non-IK outer arm naturally bent and tucked near the torso (never sticking out in a
    # scarecrow T-pose like raw `climb`'s upper_arm y=10!), while the inner hand reaches for the post.
    near_sign = -far_sign
    tucked_arms = {
        f"upper_arm.{far}": [("y", far_sign * 72), ("x", 4 if kramer else -14)],
        f"forearm.{far}": [("x", -68 if kramer else -52)],
        f"upper_arm.{near}": [("y", near_sign * 42), ("x", -38)],
        f"forearm.{near}": [("x", -44)],
    }
    inner_leg = near
    outer_leg = far
    actor.pose(arrives - 2, "climb", _shift=(0, 0, -0.045), spine=[("x", 16)],
               head=[("z", -side * 24)],
               **{f"thigh.{inner_leg}": [("x", -34)], f"shin.{inner_leg}": [("x", 42)],
                  f"thigh.{outer_leg}": [("x", 10)], f"shin.{outer_leg}": [("x", 22)],
                  **tucked_arms},
               ease="spline")
    actor.pose(arrives + 4, "climb", _shift=(0, 0, 0.01), spine=[("x", 32 if kramer else (26 if rear else 20))],
               head=[("z", -side * 18)],
               **{f"thigh.{inner_leg}": [("x", -90 if rear else -68)],
                  f"shin.{inner_leg}": [("x", 98 if rear else 76)],
                  f"thigh.{outer_leg}": [("x", -52 if rear else -18)],
                  f"shin.{outer_leg}": [("x", 72 if rear else 36)],
                  **tucked_arms},
               ease="out")
    actor.pose(sits - 4, "climb", _shift=(0, 0.02, -0.16), spine=[("x", 12)],
               head=[("z", -side * 8)],
               thigh=[("x", -80)], shin=[("x", 82)],
               **tucked_arms,
               ease="spline")
    actor.pose_keys.key(sits, target_pose, "smooth")
    # Brief elastic seat-bounce compression upon landing in the cushion (zero outside sits..sits+7)
    actor.layer(lambda f: {
        "spine": [("x", 5.0 * math.sin(math.pi * (f - sits) / 6.0) * math.exp(-0.26 * (f - sits)))],
        "head": [("x", -4.0 * math.sin(math.pi * (f - sits - 1.5) / 6.0) * math.exp(-0.26 * max(0.0, f - sits - 1.5)))]
        if f >= sits + 1 else [],
    } if sits <= f <= sits + 7 else {})


def build(c):
    c.camera.key(256,pos=(0,0,1.18),target=(0,10,1.18),zoom=300)
    cart=c.prop(vehicles.cart,name="golf cart")
    cx,cy,scale=172,172,53
    path=[(f,cx+rear-277,cy,scale,-76,0) for f,rear in REAR]
    key_path(cart,c,path,256,359)
    ground(c,cart,cart=True,lamp=False)
    passengers(c,cart,256,359,5)
    for name,arrives,sits,side,gait in (("elaine",277,293,1,"stride"),
          ("susan",286,302,-1,"trot"),("george",309,327,-1,"puff"),
          ("kramer",343,355,1,"run")):
        board(c.actors[name],cart,arrives,sits,side,gait)
    scooter=c.prop(vehicles.scooter,name="mobility scooter")
    path=[(256,-220,236,81,82,0),(282,-165,236,82,82,0),(290,-36,235,88,77,0),
          (299,122,227,83,75,0),(305,151,226,85,76,0),(313,232,232,92,61,0),
          (320,423,278,112,45,0),(325,428,289,136,-52,0),(329,56,284,140,-82,-3),
          (333,-231,263,112,-96,0),(359,-490,260,92,-102,0)]
    key_path(scooter,c,path,256,359)
    ground(c,scooter)
    rider(c,scooter,256,359,5)
    c.sun(az=-35,el=51,strength=1.8,color=(.90,.94,1),angle=14)
    c.ambient(.3,(.58,.61,.77))
    c.lamp((1.4,4,3.2),235,(1,.84,.67),radius=.6)
