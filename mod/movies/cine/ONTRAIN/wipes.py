"""ONTRAIN's plate functions.

The roof close-up (f60-92): FF7's frame with Cloud wiped out of it.

He crouches on the roof in front of a wall and then a tunnel going past sideways, so what is
behind him is a blur along the rows of the picture: each row of his box is filled from the
pixels at its two ends (gang.wipe). The box follows him as the roof slides under FF7's
camera (common.edge: the right edge of his highlights, measured on every frame)."""
import gang
from common import ROOF_Y, edge

# Cloud, with his hair's spikes and his sword arm, reaches from 112 px left of that edge to 58 px
# right of it, and from the picture's top down to his boots on the roof
LEFT, RIGHT = 112, 58


def roof(f, ff7, cut):
    img = ff7(f)
    x = edge(f)
    if x + RIGHT < 0:
        return img
    return gang.wipe(img, (x - LEFT, 0, x + RIGHT, ROOF_Y + 4), margin=4, soft=2)


def wall(frame, f):
    """The leap's foreground (f0-12): the lit wall Cloud walks up behind, which hides his legs
    until he reaches its edge (common.wall_edge). Everything under the edge stays in front
    of Jerry."""
    import numpy as np
    from common import WALKS, wall_edge
    if f > WALKS:
        return np.zeros(frame.shape[:2], np.float32)
    yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]].astype(np.float32)
    return np.clip(yy - wall_edge(f, xx) + 0.5, 0.0, 1.0)
