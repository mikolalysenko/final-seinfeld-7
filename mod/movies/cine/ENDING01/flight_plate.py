"""The two live plasma currents and the final sorting-floor spotlight."""

import cv2
import numpy as np


def warp(a, x, y):
    return cv2.remap(
        a.astype(np.float32),
        x.astype(np.float32),
        y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def mix(a, b, mask):
    return a + (b - a) * np.clip(mask, 0, 1)[:, :, None]


def streams(f, ff7):
    # A clean portion of the opening current. Follow its diagonal across the
    # entire image to fill the large face crossing the close camera.
    a = ff7((f * 3) % 55).astype(np.float32)
    y, x = np.indices(a.shape[:2], dtype=np.float32)
    u = x - 157
    v = y - 113
    ellipse = (u * 0.82 + v * 0.57) ** 2 / 80**2 + (v * 0.82 - u * 0.57) ** 2 / 46**2
    displaced = warp(a, x - 86, np.clip(y - 54, 33, 190))
    clean = mix(a, displaced, 1.0 - np.clip((ellipse - 0.70) / 0.75, 0, 1))
    return clean


def reflect_y(y):
    """Reflect through the edge of the 160-line aperture, without sampling its black bars."""
    return 33 + 157 - np.abs(np.mod(y-33,314)-157)


def current(f, ff7, a, x, y):
    """Restore the fast fibres across the moving figure from unobstructed native rays."""
    # The instant the camera enters the halo, its outer flank is a clean
    # 80-by-160 patch of fine, slanted rays. Rotate that flank into the
    # reverse angle. Use a continuous transform across the entire aperture.
    donor = ff7(120 + (f//2)%6)
    if f < 120:
        sx=39 + (x-160)*.195 + 2.2*np.sin(.054*f)
        sy=reflect_y(112 + (y-112)*.79 - (x-160)*.28 + 4*np.sin(.13*f))
        plate=warp(donor,sx,sy)
        edge=a[38:185,282:315]
        # Preserve the momentary glare from the passing layers, including
        # the big exposure changes during the first tumble.
        gain=np.clip((edge.mean()+45)/(plate.mean()+45),.54,1.70)
        plate=plate*gain
        xc=np.interp(f,[60,82,98,119],[103,119,123,139])
        yc=np.interp(f,[60,82,98,119],[105,108,116,124])
        mask=np.clip((1.58-((x-xc-.51*(y-yc))/153)**2-((y-yc)/145)**2)/.42,0,1)
        return mix(a,plate,mask)
    if f < 714:
        # Rotate the same two-dimensional streak texture to follow the
        # steep current on return. The native light pours in on both sides.
        sx=42 + .15*(y-112) + 2*np.sin(f*.09)
        sy=reflect_y(110 + .52*(x-160) + .15*(y-112))
        plate=warp(donor,sx,sy)
        cx=np.interp(f,[682,698,713],[158,164,180])
        cy=np.interp(f,[682,698,713],[114,87,65])
        rx=np.interp(f,[682,695,713],[58,74,117])
        ry=np.interp(f,[682,695,713],[82,122,148])
        mask=np.clip((1.50-((x-cx+.25*(y-cy))/rx)**2-((y-cy)/ry)**2)/.46,0,1)
        native_light=a[32:185,12:68].mean()
        plate*=np.clip((native_light+45)/(plate.mean()+45),.66,1.65)
        return mix(a,plate,mask)
    # The camera on Jerry's face sees the open end of the same current.
    # The gentle spread keeps the lines converging outside the shot.
    sx=40+.203*(x-160)
    sy=reflect_y(111+(y-112)*(.68+.32*x/320)-.12*(x-160))
    return warp(donor,sx,sy)*.83


def distant_return(f,a,x,y):
    times=[120,126,132,140,151,160,180]
    footx=np.interp(f,times,[94,117,139,149,155,158,159])
    footy=np.interp(f,times,[52,75,96,104,109,111,112])
    headx=np.interp(f,times,[190,182,171,162,160,160,160])
    heady=np.interp(f,times,[142,132,122,115,113,112,112])
    radius=np.interp(f,times,[25,20,12,6,3,1.6,.8])
    dx=headx-footx; dy=heady-footy
    t=np.clip(((x-footx)*dx+(y-footy)*dy)/max(1,dx*dx+dy*dy),0,1)
    dist=np.hypot(x-footx-dx*t,y-footy-dy*t)
    # The second boot sticks below the diagonal at the first wide frame.
    lowx=np.interp(f,times,[128,135,151,154,157,159,159])
    lowy=np.interp(f,times,[143,133,125,117,113,112,112])
    ux,uy=headx-lowx,heady-lowy
    v=np.clip(((x-lowx)*ux+(y-lowy)*uy)/max(1,ux*ux+uy*uy),0,1)
    dist=np.minimum(dist,np.hypot(x-lowx-ux*v,y-lowy-uy*v))
    cx=np.interp(f,times,[220,198,172,161,159,159,159])
    cy=np.interp(f,times,[132,125,118,114,112,112,112])
    # Adjacent angular sector of the very same light front.
    u,v=x-cx,y-cy
    donor=warp(a,cx-.63*u+.77*v,reflect_y(cy-.77*u-.63*v))
    return mix(a,donor,np.clip((radius*1.52-dist)/max(2,radius*.46),0,1))


def picture(f, ff7, cut):
    a = ff7(f).astype(np.float32)
    y, x = np.indices(a.shape[:2], dtype=np.float32)
    if 181 <= f <= 681:
        return a
    if 120 <= f <= 180:
        a=distant_return(f,a,x,y)
    elif f < 60:
        # Only the figure at the core of the moving ball is replaced. The
        # bright leading rim and the wake crossing the frame belong to the disc.
        scale = np.interp(
            f,
            [0, 56, 120, 130, 140, 152, 165, 180],
            [1, 0.9, 1.48, 0.76, 0.43, 0.22, 0.09, 0.04],
        )
        cx = np.interp(f, [0, 56, 120, 132, 155, 180], [151, 164, 189, 174, 159, 159])
        cy = np.interp(f, [0, 56, 120, 132, 155, 180], [111, 120, 125, 115, 112, 112])
        u, v = x - cx, y - cy
        ellipse = ((u * 0.82 + v * 0.57) / (41 * scale + 1)) ** 2 + (
            (v * 0.82 - u * 0.57) / (29 * scale + 1)
        ) ** 2
        # Reconstruct the illuminated interior from the actor-free vortex.
        donor = warp(
            ff7(162), 158 + u / (3.7 * scale + 0.1), 113 + v / (3.7 * scale + 0.1)
        )
        a = mix(a, donor, np.clip((1.58 - ellipse) / 0.65, 0, 1))
    elif f < 120 or 682 <= f <= 768 or f >= 822:
        a = current(f, ff7, a, x, y)
    elif f <= 788:
        # The lit floor and its fall-off expand as the camera moves down to
        # Newman. Continue the unobstructed side of this same pool of light.
        cx = np.interp(f, [769, 788], [155, 143])
        w = np.interp(f, [769, 788], [19, 55])
        blob = np.clip(1 - (np.abs(x - cx) / (w * 1.35)) ** 4, 0, 1)
        donor = warp(a, np.clip(cx + w * 1.55 + abs(x - cx) * 0.35, 0, 319), y)
        a = mix(a, donor, blob)
    else:
        # Defocused lip of the spotlight behind the courier's head.
        u = np.median(a[32:191, 0:17], axis=1)
        a[32:191] = cv2.GaussianBlur(u[:, None, :], (1, 11), 2.2)
    a[:32] = 0
    a[192:] = 0
    return np.clip(a, 0, 255)


def foreground(frame, f):
    """Native speed lines pass in front of the cast without carrying facial detail."""
    a = frame.astype(np.float32)
    out = np.zeros((*a.shape[:2], 4), np.float32)
    out[:32, :, 3] = 1
    out[192:, :, 3] = 1
    if f in range(60, 120) or 682 <= f < 714:
        # Measure long coherent fibres. A short facial highlight cannot fill
        # this aperture; remove chroma before carrying the light to the lens.
        light = a.mean(2)
        # Blur along travel and extract detail across it. This isolates the
        # thin optical streaks while attenuating the actor and broad highlights.
        angle = 26 if f < 120 else -57
        center = (160.0, 112.0)
        rotate = cv2.getRotationMatrix2D(center, angle, 1)
        aligned = cv2.warpAffine(
            light, rotate, (320, 224), borderMode=cv2.BORDER_REFLECT_101
        )
        along = cv2.GaussianBlur(aligned, (0, 0), sigmaX=13, sigmaY=0.46)
        broad = cv2.GaussianBlur(along, (0, 0), sigmaX=3, sigmaY=3.3)
        fine = np.clip((along - broad - 2) / 40, 0, 1)
        shine = fine * np.clip((along - 52) / 130, 0, 1) * 0.44
        shine += np.clip((along - 120) / 230, 0, 0.16)
        inverse = cv2.invertAffineTransform(rotate)
        shine = cv2.warpAffine(
            shine, inverse, (320, 224), borderMode=cv2.BORDER_REFLECT_101
        )
        out[32:192, :, :3] = (248, 243, 237)
        out[32:192, :, 3] = shine[32:192]
    elif f < 60 or 120 <= f <= 165:
        # A soft, luminous veil remains in front of the distant silhouette.
        halo = np.clip((a.mean(2) - 125) / 130, 0, 1)
        # Sample the envelope, never the small silhouette inside it.
        out[32:192, :, :3] = [250, 240, 222]
        out[32:192, :, 3] = halo[32:192] * 0.56
    return out
