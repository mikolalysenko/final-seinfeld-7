"""Low camera crossing below the Highwind's rail, with the envelope overhead."""
from gang import at_keys

# Lower silhouette of the overhead engine and envelope, traced across the frame.
# Points run left to right at intervals of 20 native pixels.
ENVELOPE = [
    (391, (177,151,142,128,119,116,148,151,150,143,131,116,89,75,62,52,43)),
    (399, (85,82,81,104,114,118,116,108,91,65,48,41,32,21,13,3,-6)),
    (407, (43,43,66,76,79,75,62,40,30,23,17,12,7,2,-5,-8,-8)),
    (415, (43,46,39,19,4,-8,-8,-8,-8,-8,-8,-8,-8,-8,-8,-8,-8)),
    (424, (-8,)*17),
]


def overhead(f, ff7, cut):
    import cv2
    import numpy as np

    a = ff7(f)
    y, x = np.mgrid[:224, :320].astype('float32')
    # Follow the camera across the stars. The upper part of this exposure
    # is unobstructed, including the atmospheric haze toward the horizon.
    clean = ff7(425)[:50]
    sky = cv2.remap(clean, x + (f-425)*2, y*.87 + (f-425)*.4,
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # The first jolt lights the star field and canopy from below.
    sky *= at_keys([(391,1),(399,1.37),(407,1.06),(412,1)],f,smooth=False)
    roof = np.interp(x, np.arange(17)*20, at_keys(ENVELOPE,f,smooth=False))
    roof_mask = np.clip(roof-y+.5, 0, 1)
    if f <= 402:
        # Frank's predecessor crosses the envelope at the start. Extend the
        # same rib along its diagonal, keeping the engine below it intact.
        cx,cy = at_keys([(391,(204,54)),(399,(233,53)),(402,(244,56))],f,smooth=False)
        src = cv2.remap(a, x-84, y+35,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        radius = np.maximum(abs(x-cx)/63, abs(y-cy-39)/62)
        mix = np.clip((1.05-radius)*12,0,1)[...,None]
        a = a*(1-mix)+src*mix
    result = sky*(1-roof_mask[...,None]) + a*roof_mask[...,None]
    # The cast clears the riveted cabin wall as the camera turns up.
    wall = at_keys([(391,330),(432,329),(436,312),(440,282)], f, smooth=False)
    wall_mask = np.clip(x-wall-y*.014,0,1)*np.clip((146-y)/3,0,1)
    return result + (ff7(f)-result)*wall_mask[...,None]


def low_camera(c):
    # Camera poses fitted to both men's head centres and the upper brass rail.
    # As the camera rises above the handrail its near face drops out of frame.
    rows = [
        (391, (3.275,-1.759,.539), (1.439,-.779,1.164), 276,2.71),
        (399, (3.109,-1.949,.694), (1.297,-.900,1.207), 281,4.52),
        (407, (3.068,-2.375,.720), (1.095,-1.126,1.141), 300,1.03),
        (415, (2.966,-2.298,1.036), (1.276,-1.027,1.125), 284,.24),
        (425, (2.762,-2.287,1.212), (1.252,-.950,1.198), 286,.16),
        (436, (2.219,-2.417,1.323), (1.234,-.738,1.199), 280,.08),
        (440, (2.135,-2.393,1.451), (1.264,-.717,1.166), 280,.12),
    ]
    for f,pos,target,zoom,roll in rows:
        c.camera.key(f, pos=pos, target=target, zoom=zoom, roll=roll, ease="linear")
    c.exposure(391,.67)
    c.exposure(399,.89)
    c.exposure(409,.67)
    c.exposure(440,.67)
