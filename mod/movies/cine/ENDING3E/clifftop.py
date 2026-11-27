"""Cliff-top arrival and the Air Buddies epilogue beat: a pup picks up the lone
five-hundred-year-old Vandelay muffin stump, brings it back to nobody, sets it down,
and drops into a tail-wagging play-bow waiting for someone to throw it."""

import json
import math
from pathlib import Path


def stump(c):
    from OPENINGE import props

    def model(stage):
        ob, points = props.muffin_stump(stage)
        # Slightly larger so the classic muffin stump reads unmistakably in the pup's mouth & on the ledge
        scale = 1.45
        for v in ob.data.vertices:
            v.co *= scale
        return ob, {name: tuple(v * scale for v in point) for name, point in points.items()}

    return c.prop(model, name="single Vandelay stump")


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def build(c):
    from mathutils import Vector
    import ascent_rig as rig
    import family_camera

    family_camera.light(c)
    dogs = [
        rig.Retriever(c, "descendant", True, 1.35),
        rig.Retriever(c, "pup left", False, 0.52),
        rig.Retriever(c, "pup right", False, 0.50),
    ]
    dense = c.first < 800 and not bool(c.job.get("only"))
    rig.keys(c, dogs, c.first, c.last, dense=dense)
    cake = stump(c)

    # Override left pup (`dogs[1]`) from f633..last with the full fetch-and-wait beat:
    #   f633..662: runs onto the sunlit cliff edge, spots the lone Vandelay muffin stump
    #   f662..674: crouches & dips nose to stump, opens jaw wide, GRABS stump cleanly at f674!
    #   f674..698: lifts head triumphantly, turns inward (-58 deg yaw), trots proudly across cliff carrying stump!
    #   f698..706: dips head & sets the muffin stump gently down for nobody at f704!
    #   f706..799: hops back half a step into a tail-wagging play-bow waiting for someone to throw it!
    pup = dogs[1]
    pup.proof = []
    step = 8 if dense else 1
    times = [c.first + i / step for i in range((c.last - c.first) * step + 1)]
    s = pup.s
    base_y = rig.root_y(675, rig.ORIGIN + 0.6, 675)

    for f in times:
        root, soles, angles = rig.ground(pup, f, (-1.2, rig.ORIGIN + 0.6), 5, 0.13, 668, apply=False)
        if f < 660:
            # Running up onto the cliff edge, sighting the muffin stump ahead
            rig.ground(pup, f, (-1.2, rig.ORIGIN + 0.6), 5, 0.13, 668, apply=True)
            continue

        # Base planted stance at arrival point
        rx, ry, rz = root[0], root[1], root[2]
        # Compute phase weights
        # 1. Pickup dip: peaks at f674
        if 660 <= f < 674:
            u = _smoothstep((f - 660) / 14.0)
            pick_w = u
        elif 674 <= f < 681:
            pick_w = 1.0 - _smoothstep((f - 674) / 7.0)
        else:
            pick_w = 0.0

        # 2. Fetch turn & proud prancing trot inward (f676..698)
        trot_u = _smoothstep((f - 676) / 22.0)
        trot_active = math.sin(math.pi * max(0.0, min(1.0, (f - 677) / 20.0)))

        # 3. Drop dip: peaks at f704
        if 698 <= f < 704:
            drop_w = _smoothstep((f - 698) / 6.0)
        elif 704 <= f < 711:
            drop_w = 1.0 - _smoothstep((f - 704) / 7.0)
        else:
            drop_w = 0.0

        # 4. Play-bow wait (f709..last): front chest dips low, rump high, happy wagging tail!
        bow_w = _smoothstep((f - 709) / 8.0)

        # Yaw: faces straight (-y) at pickup, then turns +115 deg (toward camera-right in clear 3/4 view!)
        # so the viewer clearly sees the Vandelay muffin stump held in the happy puppy's jaws as it trots
        # across the sunlit cliff, drops it for nobody, and play-bows waiting for someone to throw it!
        yaw = 112.0 * trot_u - 12.0 * bow_w
        # Prancing step bounce during the proud carry trot (f677..697)
        prance = 0.028 * s * abs(math.sin((f - 677) * 0.72)) * trot_active
        # Body pitch: dips forward for pickup/drop, bows front chest low for play-bow!
        dip_z = (0.075 * pick_w + 0.068 * drop_w + 0.088 * bow_w) * s
        tilt = 18.0 * pick_w + 15.0 * drop_w + 20.0 * bow_w - 6.0 * trot_active
        roll = 5.0 * math.sin((f - 677) * 0.72) * trot_active + 3.0 * math.sin(f * 0.25) * bow_w

        # Head motion: dips down to stump at pickup & drop, held proud & high while carrying,
        # tilted up eagerly & curiously during the play-bow wait!
        nod = (
            58.0 * pick_w
            + 52.0 * drop_w
            - 14.0 * trot_active
            - 26.0 * bow_w
            + 4.5 * math.sin(f * 0.22) * bow_w
        )
        head_roll = 10.0 * math.sin((f - 712) * 0.16) * bow_w + 5.0 * math.sin((f - 677) * 0.6) * trot_active
        head_yaw = 10.0 * math.sin((f - 712) * 0.11) * bow_w

        # Jaw: opens wide just before clamping at f674, grips stump snugly (12 deg) during carry,
        # opens to release at f704, then happy open panting smile (18 deg) in play-bow!
        if 666 <= f < 674:
            jaw_open = 16.0 + 16.0 * _smoothstep((f - 666) / 6.0)
        elif 674 <= f <= 702:
            jaw_open = 11.0  # snug bite around the Vandelay muffin stump!
        elif 702 < f <= 708:
            jaw_open = 11.0 + 18.0 * math.sin(math.pi * (f - 702) / 6.0)
        else:
            jaw_open = 18.0 + 3.0 * math.sin(f * 0.55)

        # Ears & tail: pure golden retriever puppy joy!
        ear_flare = 8.0 + 14.0 * trot_active + 10.0 * bow_w + 5.0 * abs(math.sin(f * 0.45))
        ear_sweep = 4.0 + 12.0 * trot_active - 8.0 * bow_w
        wag_amp = 0.70 + 0.35 * trot_active + 0.40 * bow_w
        wag_speed = 0.78 if (trot_active > 0.1 or bow_w > 0.1) else 0.52

        # Compute planted/prancing paws in rotated local space around (rx, ry, 5.0)
        rot_z = math.radians(yaw)
        cz, sz = math.cos(rot_z), math.sin(rot_z)
        stance_soles = {}
        stance_angles = {}
        for k in rig.LEGS:
            j = pup.joints[k]
            front = k[0] == "F"
            # Play-bow stretches front paws forward cleanly while hind paws stay planted!
            lx = j.x * (1.12 if (front and bow_w > 0) else 1.0)
            ly = j.y - (0.095 * s * bow_w if front else -0.02 * s * bow_w)
            # Bouncy alternating paw lifts during the proud carry trot
            step_lift = 0.0
            step_stride = 0.0
            if trot_active > 0.01:
                ph = (f - 677) * 0.72 + rig.GAIT_OFFSETS[k] * math.tau
                step_lift = max(0.0, math.sin(ph)) * 0.065 * s * trot_active
                step_stride = math.cos(ph) * 0.055 * s * trot_active
            wx = rx + lx * cz - (ly + step_stride) * sz
            wy = ry + lx * sz + (ly + step_stride) * cz
            stance_soles[k] = (wx, wy, 5.0 + step_lift)
            stance_angles[k] = 0.0

        rig.pose(
            pup,
            f,
            (rx, ry, 5.0 + prance - dip_z),
            stance_soles,
            stance_angles,
            tilt=tilt,
            roll=roll,
            yaw=yaw,
            nod=nod,
            head_roll=head_roll,
            head_yaw=head_yaw,
            jaw_open=jaw_open,
            ears=(ear_flare, ear_sweep),
            wag=wag_amp,
            wag_phase=f * wag_speed,
            tail_pitch=0.0 + 10.0 * bow_w,
            stance={k: True for k in rig.LEGS},
            cycle=3000,
        )

    if dense:
        for prop in c.props.values():
            if prop is not cake:
                prop.bake(times)

    family_camera.follow(c, dogs[0], family_camera.SUMMIT)
    shifts = family_camera.place_family(c, dogs, "summit")

    if c.first >= 800:
        cake.visible(c.first, False)
        cake.key(c.first, pos=(0.0, 0.0, 0.0))
    else:
        # Key the lone Vandelay muffin stump in exact world coordinates using the left pup's solved lane shifts!
        # Pickup at f674, carried snugly inside pup's jaws f674..704, set down on the sunlit ledge at f704..last!
        def mouth_world(f):
            return pup.head.point(f, "mouth") + shifts[f]

        def ledge_z(f):
            return min(p.point(f, (0, 0, 0)).z for p in pup.feet.values()) + shifts[f].z

        pickup_pos = Vector((mouth_world(674).x, mouth_world(674).y, ledge_z(674)))
        drop_pos = Vector((mouth_world(704).x, mouth_world(704).y, ledge_z(704)))
        stump_mid = Vector((0.0, 0.0, -0.028))

        for f in range(c.first, c.last + 1):
            if f < 674:
                cake.key(f, pos=tuple(pickup_pos), rot=(0.0, 0.0, 12.0), ease="linear")
            elif f <= 704:
                mp = mouth_world(f)
                _, q, _ = pup.head.matrix(f).decompose()
                rot_deg = tuple(math.degrees(a) for a in q.to_euler("XYZ"))
                cake.key(f, pos=tuple(mp + q @ stump_mid), rot=rot_deg, ease="linear")
            else:
                cake.key(f, pos=tuple(drop_pos), rot=(0.0, 0.0, -48.0), ease="linear")

        Path(c.job["out"], "fetch-target.json").write_text(
            json.dumps(
                {
                    "pickup_frame": 674,
                    "drop_frame": 704,
                    "pickup_pos": list(pickup_pos),
                    "drop_pos": list(drop_pos),
                },
                indent=2,
            )
            + "\n"
        )

    Path(c.job["out"], "contact-targets.json").write_text(
        json.dumps({dog.name: dog.proof for dog in dogs}) + "\n"
    )
