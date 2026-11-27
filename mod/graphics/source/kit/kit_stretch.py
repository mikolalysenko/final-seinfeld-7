"""Recipe-side helper (T168): FF7 bone lengths for a kit body, without touching src/fs7/modelkit (T167 owns it)."""
import numpy as np
from fs7 import intake


def stretch(k, factors: dict) -> dict:
    """Lengthen bones of a Kit by factor (battle: a bone's length places its children; field: its own
    joint, T145), moving FF7's geometry and the skeleton the kit writes; returns the lengths."""
    model = intake.target_model(k.target)
    field = k.kind == "field"
    lengths = {}
    for b, f in factors.items():
        b = k.roles[b] if isinstance(b, str) else b
        old = model.bones[b][0] if field else model.skeleton.bones[b].length
        lengths[b] = int(round(old * f))
    probs = intake.length_problems(k.target, lengths)
    if probs:
        raise ValueError("; ".join(probs))
    old = {b: m.copy() for b, m in k.ref.bones.items()}
    intake.reproportion(k.ref, lengths)
    old_joint = {b: m[:3, 3].copy() for b, m in old.items()}
    for b in np.unique(k.bone):
        m = k.ref.bones[int(b)] @ np.linalg.inv(old[int(b)])
        sel = k.bone == b
        flat = k.pos[sel].reshape(-1, 3)
        k.pos[sel] = (np.c_[flat, np.ones(len(flat))] @ m.T)[:, :3].reshape(-1, 3, 3)
    # the bone that spans a lengthened gap stretches along it (else the limb opens at the joint):
    # battle: bone p's length places its children, so p's own geometry spans it; field: bone b's
    # length is its offset from its parent, which the parent's geometry spans
    for b, f in factors.items():
        b = k.roles[b] if isinstance(b, str) else b
        if field:
            span, end = k.ref.parent.get(b, -1), b
        else:
            kids = [c for c, p in k.ref.parent.items() if p == b]
            if not kids:
                continue
            span, end = b, kids[0]
        if span < 0 or span not in k.ref.bones:
            continue
        a = k.ref.joint(span)
        d = k.ref.joint(end) - a
        n = np.linalg.norm(d)
        if n < 1e-6:
            continue
        d /= n
        sel = k.bone == span
        v = k.pos[sel] - a
        along = (v @ d)[..., None] * d
        k.pos[sel] = a + along * f + (v - along)
    return lengths
