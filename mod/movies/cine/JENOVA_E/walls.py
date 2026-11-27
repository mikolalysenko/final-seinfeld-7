"""Plates JENOVA_E's cuts make for themselves (`"plate": {"fn": "walls:profile"}`, docs/FMV.md
"Plates"): FF7's own frames with its figure smudged out where one keyed box is not enough."""
import numpy as np


def profile(f, ff7, cut):
    """Shot 2's wall: FF7's frame without its profile in the corner (and the hair that stands up
    over it), and without its gloved hand in the middle, each smudged out of the dark wall around
    it; nothing brighter than 90 is a source, so the chrome figure does not smear in. f165 is
    FF7's dissolve from shot 1 with its figure ghosted over the wall: f167 stands in for f165-166."""
    from PIL import Image, ImageFilter

    from fs7.previs.render import inpaint
    fr = ff7(max(f, 167))
    m = np.zeros(fr.shape[:2], bool)
    m[84:224, 0:139] = True          # the head and shoulder
    m[52:84, 0:126] = True           # the hair over it
    m[96:224, 139:229] = True        # the hand
    lum = fr @ np.array([0.299, 0.587, 0.114], np.float32)
    bright = np.asarray(Image.fromarray(((lum > 90) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0
    fill = inpaint(fr.astype(np.uint8), m | bright).astype(np.float32)
    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(np.float32)[..., None] / 255
    return fr * (1 - soft) + fill * soft            # a soft edge: the wall's own detail fades into the smudge


def closeup(f, ff7, cut):
    """Complete the chamber from its two unoccluded side pipes and the scuffed floor between them."""
    import cv2
    from gang import box_at

    a = ff7(f).astype(np.float32)
    y, x = np.indices(a.shape[:2], dtype=np.float32)
    # The left pipe and its caution band are exposed during the early turn.
    # The right pipe is exposed when the shoulder clears it at the end.
    # Keep the same depth, camera travel and floor height across both halves.
    rx, dy, scale = box_at([
        (465, 84, 43, 1.12), (469, 49, 30, 1.08), (473, 19, 13, 1.03),
        (479, 4, 2, 1.00), (489, 0, 0, 1.00),
    ], f)
    u = (x - 160 - rx) / scale + 160
    v = (y - 110 - dy) / scale + 110
    # Sample the exposed flanks of the final angle. Centre ground is the
    # same floor under the pipe, mirrored across its stone joint.
    side = ff7(489).astype(np.float32)
    right = u >= 150
    nearest = np.where(right, 319 - 58*np.tanh(np.abs(319-u)/58), 64*np.tanh(np.abs(u)/64))
    side_y = np.clip(v, 0, 179 - 0.46 * (np.where(right, 319-nearest, nearest)))
    rebuilt = cv2.remap(side, nearest.astype(np.float32), side_y.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # The actual visible pipes along both margins come straight from this exposure.
    # The boundary follows the outside hair and shoulder through the moving lens.
    left, right_edge, foot = box_at([
        (465, 137, 336, 87), (467, 106, 331, 70), (469, 89, 326, 57),
        (471, 84, 317, 50), (473, 79, 289, 43), (475, 78, 268, 37),
        (479, 78, 244, 26), (489, 79, 229, 21),
    ], f)
    left_edge = left - np.maximum(y-36, 0) * foot/161
    r_edge = right_edge + 8 - np.minimum(y, 146)*0.08 + np.maximum(y-146, 0)*1.4
    keep = np.clip(np.maximum(left_edge-x, x-r_edge)/8, 0, 1)[..., None]
    gain = float(np.interp(f,[465,473,489],[.60,.78,1]))
    plate = rebuilt * gain * (1-keep) + a*keep
    if f == 465:
        plate = plate*.7 + ff7(463)*.3
    return plate
