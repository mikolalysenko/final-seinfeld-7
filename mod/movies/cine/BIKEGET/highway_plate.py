"""Reproject the empty highway onto its road, parapets and distant skyline."""
import numpy as np
from PIL import Image


def travel(view, vanish, dest, forward, zoom=1):
    # Intersect output-camera rays with the ground and the parallel barriers.
    # Big near lane markings pass under the axle-height camera faster than
    # the lamps and gantries. The distant skyline takes only the camera turn.
    y,x = np.mgrid[:224,:320].astype(np.float32)
    dx,dy = (x-dest[0])/zoom,(y-dest[1])/zoom
    inv_ground = np.maximum(0,dy/165)
    inv_side = np.maximum(-dx/1450,dx/1950)
    # The wall caps and the lamp line meet the same vanishing point; taper
    # the wall depth above the cap so the distant skyline has little parallax.
    cap = np.maximum(.4,1+np.minimum(0,dy)/63)
    inverse = np.maximum(inv_ground,inv_side*cap)
    # A camera advance can expose new road ahead but never new pixels in the sky.
    denom = 1+forward*np.maximum(.02,inverse)
    u = np.clip(vanish[0]+dx/denom,0,319)
    v = np.clip(vanish[1]+dy/denom,0,223)
    xx,yy = u.astype(int),v.astype(int)
    ux,vy = (u-xx)[:,:,None],(v-yy)[:,:,None]
    xn,yn = np.minimum(xx+1,319),np.minimum(yy+1,223)
    return ((1-ux)*view[yy,xx]+ux*view[yy,xn])*(1-vy) + ((1-ux)*view[yn,xx]+ux*view[yn,xn])*vy


def landing(f,ff7,cut):
    t = (f-627)/32
    return travel(ff7(628),(82,87),(82-21*t,87-4*t),.75*t,1+.32*t)


def launch(f,ff7,cut):
    # The view at the end of the braking insert is clear except for the distant
    # bike. Replace that small patch with the same road/gantry from the landing.
    from PIL import ImageFilter
    a = ff7(671).copy()
    y,x = np.mgrid[:224,:320]
    # The backgrounds are close variants of the same road section. Register
    # the facing gantry directly above the patch before it is photographed.
    donor = travel(ff7(628),(82,87),(46,85),.4,1.08)
    mask = Image.fromarray(((((x-62)/15)**2+((y-80)/21)**2<1)*255).astype(np.uint8))
    alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.2)))[:,:,None]/255
    base = a*(1-alpha)+donor*alpha
    t = (f-660)/21
    return travel(base,(46,85),(49-5*t,88-4*t),.17*t,1)
