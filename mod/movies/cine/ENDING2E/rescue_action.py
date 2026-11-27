"""Shared development choreography from Elaine's reaction through the ledge catch."""

import math
import bpy
from mathutils import Vector
import common
import disney
import gang
import elaine_ledge
import ledge_world
import reaching_hand
import rescue_motion
import rescue_grip

FIRST, LAST = 1023, 1191
GRIP = Vector((0.33, -1.66, -1.36))


def extend_world(c):
    mat = ledge_world.stone(c)
    rescue_motion.current(c)
    for column in range(-5, 3):
        for row in range(-4, 5):
            ledge_world.rock(
                c,
                f"west cavern {column} {row}",
                (-4.7, column * 1.6, row * 1.65),
                (1.5, 2.0, 2.1),
                mat,
                3400 + column * 100 + row,
            )
    mesh = bpy.data.meshes.new("west cavern backing")
    mesh.from_pydata(
        [(-5.5, -12, -9), (-5.5, 6, -9), (-5.5, 6, 10), (-5.5, -12, 10)],
        [],
        [(0, 1, 2, 3)],
    )
    mesh.materials.append(mat)
    ob = bpy.data.objects.new("west cavern backing", mesh)
    c.scene.collection.objects.link(ob)
    ledge_world.rock(
        c,
        "upper foothold root",
        (-3.3, -2, -0.85),
        (1.6, 1, 0.7),
        mat,
        221,
        flat_top=True,
    )
    ledge_world.rock(
        c, "lower shelf buttress", (-2, -0.65, -3.2), (2.4, 3.8, 1.8), mat, 229
    )
    ledge_world.rock(
        c,
        "Jerry landing shelf",
        (*rescue_motion.ROOT, -2.65),
        (2.6, 1.9, 0.9),
        mat,
        228,
        flat_top=True,
    )
    ledge_world.rock(
        c,
        "rescue supporting lip",
        (0.33, -1.15, -1.65),
        (0.64, 0.80, 0.50),
        mat,
        481,
        flat_top=True,
    )
    c.lamp((-3, -3, 1.8), energy=150, color=(1, 0.88, 0.67), radius=1.4)
    for name in ["Elaine supporting ledge", "left hand support"]:
        ob = bpy.data.objects[name]
        start = ob.location.copy()
        for f in range(FIRST, LAST + 1):
            t = max(0, (f - 1073) / 15)
            ob.location = start + Vector((2.8 * t * t, 0, -4.9 * t * t))
            ob.rotation_euler = (0, 0.25 * t, -0.12 * t)
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_euler", frame=f)
        common.linear(ob)


def jerry_leadin(c):
    a = gang.cast(c, "jerry", head="neutral")
    for f in range(970, 1023):
        falling = common.smooth((f - 985) / 12)
        compression = common.smooth((f - 1008) / 6) * (
            1 - 0.3 * common.smooth((f - 1015) / 7)
        )
        a.place(f, pos=(*rescue_motion.ROOT, rescue_motion.floor_height(f)), yaw=105)
        a.pose(
            f,
            "stand",
            _shift=(0, 0, -0.10 * compression),
            spine=[("x", 7 * compression)],
            chest=[("x", 5 * compression)],
            head=[("x", -8 - 14 * common.smooth((f - 991) / 11)), ("z", -10)],
            upper_arm=[("y", 73 - 35 * falling), ("x", -10 * falling)],
            forearm=[("x", -12 - 20 * falling)],
            fingers=[("y", 15)],
        )
    rescue_motion.fit_feet(c, a)
    return a


def free_limbs(a, f, weight):
    bones = ["foot.L", "foot.R"]
    if a.name != "jerry":
        bones += ["hand.L", "hand.R"]
    for bone in bones:
        if bone in a.reaches:
            target, hint, _ = a.reaches[bone].at(1022 if a.name == "jerry" else 969)
            a.reach(bone, f, target, hint=hint, weight=weight, ease="linear")
        if bone in a.aims:
            target, _, _ = a.aims[bone].at(1022 if a.name == "jerry" else 969)
            a.aim(bone, f, target, weight=weight, ease="linear")


def build(c):
    first, last = c.first, c.last
    c.first, c.last = 915, 969
    elaine_ledge.build(c)
    c.first, c.last = first, last
    elaine = c.actors["elaine"]
    hand = bpy.data.objects["Elaine reaching right hand"]
    bpy.data.objects.remove(
        bpy.data.objects["Elaine fitted jacket cuff"], do_unlink=True
    )
    extend_world(c)
    jerry = jerry_leadin(c)
    rescue_grip.cut_left_hand(jerry)
    grip_hand = rescue_grip.make(c)
    rescue_grip.support(c, grip_hand, GRIP, ledge_world.stone(c))
    for bone in ["hand.L", "hand.R"]:
        jerry.reach(bone, 1022, (0, 0, 0), weight=0)
        jerry.aim(bone, 1022, (0, 0, 0), weight=0)
    for f in range(FIRST, LAST + 1):
        leave = common.smooth((f - 1073) / 10)
        catch = common.smooth((f - 1113) / 9)
        hang = common.smooth((f - 1125) / 13)
        fall_arc = leave * (1.0 - catch)
        # Dynamic slip-and-tumble posture during mid-air fall (never a standing chess piece!)
        eroot = gang.at_keys(
            [
                (1023, (0, 0.1, 0)),
                (1073, (0, 0.1, 0)),
                (1083, (-0.60, -1.25, -0.30)),
                (1100, (-0.60, -2.85, -0.90)),
                (1113, (-0.60, -2.75, -1.35)),
                (1122, (-0.60, -2.30, -1.63)),
                (1138, (-0.60, -2.30, -2.65)),
                (1191, (-0.60, -2.30, -2.65)),
            ],
            f,
        )
        # Pendulum catch swing on body pitch/roll right after f1113
        swing_t = max(0.0, f - 1113)
        catch_swing = 9.0 * math.sin(swing_t * 0.34) * math.exp(-swing_t * 0.09) if f >= 1113 else 0.0
        elaine.place(
            f,
            pos=eroot,
            yaw=-8 * (1 - leave) + 14 * fall_arc,
            pitch=28 * fall_arc - 8 * catch + catch_swing,
            roll=-16 * fall_arc + 5 * math.sin(swing_t * 0.25) * math.exp(-swing_t * 0.08) * catch,
            ease="linear",
        )
        elaine.pose(
            f,
            "stand",
            _shift=(0, 0, -0.23 * (1 - leave)),
            spine=[("x", 8 * (1 - leave) - 10 * fall_arc + 5 * catch), ("z", -8 * fall_arc)],
            chest=[("x", 5 * (1 - leave) - 8 * fall_arc + 4 * catch)],
            neck=[("x", -8 * fall_arc + 4 * catch)],
            head=[
                ("x", 10 - 9 * common.smooth((f - 1023) / 15) - 10 * fall_arc + 6 * catch),
                ("z", -7 + 12 * fall_arc + 7 * catch),
                ("y", -8 * fall_arc),
            ],
            upper_arm=[("y", 76 * (1 - leave) + 22 * leave), ("x", 6 * (1 - leave))],
            forearm=[("x", -10 - 20 * leave)],
            fingers=[("y", 2 + 14 * catch)],
            **{
                "thigh.L": [("x", -44 * fall_arc - 12 * catch)],
                "shin.L": [("x", 72 * fall_arc + 22 * catch)],
                "thigh.R": [("x", 16 * fall_arc - 6 * catch)],
                "shin.R": [("x", 36 * fall_arc + 14 * catch)],
            },
            ease="linear",
        )
        free_limbs(elaine, f, 1 - leave)
        if f <= 1073:
            wrist = Vector((-0.195, -0.33, 0.76)) + Vector(
                (-0.025, -0.04, -0.025)
            ) * common.smooth((f - 1023) / 15)
            fingers = wrist + Vector((-0.12, -0.14, 0.09))
            elaine.reach("hand.R", f, wrist, hint=(-0.3, 0.1, -1), ease="linear")
            elaine.aim("hand.R", f, fingers, ease="linear")
            reaching_hand.key(hand, f, elaine.where(f, "hand.R"), fingers, (0, -1, 0))

        jump = common.smooth((f - 1091) / 19)
        launch = common.smooth((f - 1091) / 5)
        # Deep athletic anticipation crouch (f1083..1091) before exploding off the shelf!
        antic = math.sin(math.pi * max(0.0, min(1.0, (f - 1083) / 9.0))) if 1083 <= f <= 1092 else 0.0
        air = math.sin(math.pi * jump) if 1091 <= f <= 1112 else 0.0
        jroot = gang.at_keys(
            [
                (1023, (-2, -2, -2.2)),
                (1091, (-2, -2, -2.2)),
                (1092, (-1.985, -2, -2.10)),
                (1096, (-1.85, -2, -1.90)),
                (1110, (-0.15, -1.85, -1.15)),
                (1122, (-0.15, -1.85, -1.63)),
                (1138, (-0.15, -1.85, -2.65)),
                (1191, (-0.15, -1.85, -2.65)),
            ],
            f,
        )
        jerry.place(
            f,
            pos=jroot,
            yaw=105 * (1 - jump),
            pitch=18 * air + 0.55 * catch_swing,
            roll=-8 * air,
            ease="linear",
        )
        jerry.pose(
            f,
            "stand",
            _shift=(0, 0, -0.07 * (1 - launch) - 0.11 * antic),
            spine=[("x", 4.9 * (1 - jump) + 16 * antic - 8 * air)],
            chest=[("x", 3.5 * (1 - jump) + 10 * antic - 6 * air)],
            head=[("x", -22 + 16 * jump - 6 * antic), ("z", -10 * (1 - jump))],
            upper_arm=[("y", 38 - 28 * jump + 22 * antic), ("x", -10 + 26 * antic)],
            forearm=[("x", -32 - 22 * antic)],
            fingers=[("y", 15)],
            **{
                "thigh.L": [("x", -34 * antic - 38 * air - 10 * hang)],
                "shin.L": [("x", 54 * antic + 52 * air + 18 * hang)],
                "thigh.R": [("x", -26 * antic + 22 * air - 4 * hang)],
                "shin.R": [("x", 44 * antic + 28 * air + 12 * hang)],
            },
            ease="linear",
        )
        free_limbs(jerry, f, 1 - common.smooth((f - 1091) / 5))
        # Hold the IK weights at zero until takeoff; otherwise the first active
        # target interpolates backward and moves the rig away from its keyed hand.
        if f < 1092:
            for bone in ["hand.L", "hand.R"]:
                jerry.reach(bone, f, (0, 0, 0), weight=0)
                jerry.aim(bone, f, (0, 0, 0), weight=0)
        else:
            left = (Vector(jroot) + Vector((0.25, -0.25, 1.20))).lerp(GRIP, hang)
            left_tip = (Vector(jroot) + Vector((0.22, -0.40, 1.42))).lerp(
                GRIP + Vector((0, 0, 0.18)), hang
            )
            approach_lift = Vector(
                (0.56 * hang * (1 - hang) ** 2, 0, 0.10 * hang * (1 - hang))
            )
            left += approach_lift
            left_tip += approach_lift
            jerry.reach(
                "hand.L", f, left, hint=(0.6, -0.5, -0.5), weight=launch, ease="linear"
            )
            jerry.aim("hand.L", f, left_tip, weight=launch, ease="linear")
            right = (Vector(jroot) + Vector((-0.25, -0.20, 0.75))).lerp(
                Vector(eroot) + Vector((0.15, 0.3245, 0.72)), catch
            )
            right_tip = (Vector(jroot) + Vector((-0.25, -0.38, 0.80))).lerp(
                Vector(eroot) + Vector((-0.03, 0.3245, 0.72)), catch
            )
            jerry.reach(
                "hand.R",
                f,
                right,
                hint=(-0.8, 0.1, -0.5),
                weight=launch,
                ease="linear",
            )
            jerry.aim(
                "hand.R",
                f,
                right_tip,
                weight=launch,
                ease="linear",
            )
        if f > 1073:
            right = Vector(eroot) + Vector((-0.22, -0.47, 0.735)).lerp(
                Vector((-0.28, -0.45, 1.10)), leave
            )
            right = right.lerp(Vector(eroot) + Vector((-0.25, -0.15, 0.87)), catch)
            right_tip = (right + Vector((0, -0.20, 0.05))).lerp(
                Vector(eroot) + Vector((-0.06, -0.20, 0.85)), catch
            )
            left = Vector(eroot) + Vector((0.32, 0.07, 0.34)).lerp(
                Vector((0.28, -0.40, 1.12)), leave
            )
            left = left.lerp(
                Vector(jroot) + Vector((-0.18234, -0.0839, 1.09364)), catch
            )
            left_tip = (left + Vector((0, -0.20, 0.05))).lerp(
                left + Vector((0.15, 0.02, 0)), catch
            )
            for side, wrist, tip in [("L", left, left_tip), ("R", right, right_tip)]:
                elaine.reach(
                    "hand." + side,
                    f,
                    wrist,
                    hint=(0.5 if side == "L" else -0.5, -0.3, -0.3),
                    ease="linear",
                )
                elaine.aim("hand." + side, f, tip, ease="linear")
            normal = Vector((0, -1, 0)).lerp(Vector((0, 0, 1)), leave)
            normal = normal.lerp(Vector((0, -1, 0)), catch)
            reaching_hand.key(hand, f, elaine.where(f, "hand.R"), right_tip, normal)
        wrist = jerry.where(f, "hand.L")
        tip = jerry.where(f, "hand.L", along=1)
        root, _, _, pose = jerry.state(f)
        normal = (root @ jerry.fit @ pose["hand.L"]).to_3x3() @ Vector((0, 0, 1))
        normal = normal.lerp(Vector((0, -1, 0)), hang)
        reaching_hand.key(grip_hand, f, wrist, tip, normal)
    # Pre-IK overlap, panicked mid-air flailing legs, catch jolt & hanging pendulum sway (arms stay locked on contacts!)
    disney.overlap(elaine, "snappy", scale=0.8, exclude=("arms", "legs"))
    disney.overlap(jerry, "snappy", scale=0.8, exclude=("arms", "legs"))
    disney.alive(elaine, FIRST, 1072, style="anxious", amp=0.85, arms=0.0, hips=0.0, seed=1)
    disney.flail(elaine, 1075, 1114, intensity=0.55, arms=0.0, legs=1.1, torso=0.65, seed=2, fade=3.0)
    disney.impulse(elaine, 1113, duration=14, forward=16.0, side=-8.0, squash=0.0, head_whip=1.1, arms=0.0)
    disney.impulse(jerry, 1113, duration=14, forward=14.0, side=7.0, squash=0.0, head_whip=1.0, arms=0.0)
    disney.weightless_drift(elaine, 1126, LAST, amp=0.45, arms=0.0, legs=1.0, head=0.35, seed=3, fade=4.0)
    disney.weightless_drift(jerry, 1130, LAST, amp=0.4, arms=0.0, legs=0.95, head=0.3, seed=4, fade=4.0)
    rescue_grip.fit_cuff(c, jerry)
    reaching_hand.cuff(c, elaine, hand)
    cuff = bpy.data.objects["Jerry fitted shirt cuff"]
    cuff.name = "Elaine rescue jacket cuff"
    cuff.data.materials.clear()
    cuff.data.materials.append(
        c.principled("Elaine rescue cuff", (0.018, 0.012, 0.009), roughness=0.8)
    )
    c.notes["scope"] = (
        "Unaccepted rescue choreography/layout study f1023-1191. Catch/body/rock contacts, hand grip, anatomy, facial acting and motion require repair and independent review before encoding."
    )
    return jerry, elaine
