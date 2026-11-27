"""The gold stair enclosure and service bay underneath the tracking skid."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Motion of the gold panelling, measured in the overlapping ends of the pan.
# Keep the broad camera move smooth through the few frames filled by the rider.
TRACK = [(215,0,0),(218,0,0),(222,36,0),(226,71,-1),(230,106,-3),
         (234,138,-8),(238,163,-13),(242,180,-17),(246,191,-21),
         (250,198,-25),(255,206,-28)]


def warp(picture, matrix):
    inverse = np.linalg.inv(matrix)[:2].copy()
    inverse[:,2] += 48
    source = np.pad(picture.astype(np.uint8),((48,48),(48,48),(0,0)),mode="edge")
    return np.asarray(Image.fromarray(source).transform(
        (320,224),Image.Transform.AFFINE,inverse.flatten(),Image.Resampling.BICUBIC))


def mask(vertices, feather):
    image = Image.new('L',(320,224))
    ImageDraw.Draw(image).polygon(vertices, fill=255)
    return np.asarray(image.filter(ImageFilter.GaussianBlur(feather)),np.float32)[:,:,None]/255


def aff(a,b,x,c,d,y):
    return np.array(((a,b,x),(c,d,y),(0,0,1)),float)


def pan(f,ff7,cut):
    y,x = np.mgrid[:224,:320]
    left,right = ff7(255).copy(),ff7(217).copy()
    # The unoccupied pipes in the neighbouring shot belong to this very bay.
    # Line up the railing with the service-bay floor before replacing the haze.
    pipes = warp(ff7(363),aff(1.41,0,-202,.12,1.29,-34))
    road = left[y,np.minimum(x+109,319)]
    floor = np.clip((y-116)/14,0,1)[:,:,None]
    patch = pipes*(1-floor)+road*floor
    a = mask([(0,48),(16,41),(30,36),(78,37),(91,74),(86,114),
              (110,148),(125,181),(106,205),(49,198),(0,168)],3.2)
    left = left*(1-a)+patch*a
    # Continue the far stair stringer and the horizontal lights into the area
    # hidden by the airborne motorcycle. Leave the stair nosings below it intact.
    srcx = np.minimum(x,187+np.abs((x-184)%30-15))
    # The top of the stringer and the flight meet a horizontal landing at row 119.
    srcy = np.clip(y-np.maximum(0,x-srcx)*.47,0,223).astype(int)
    patch = right[srcy,srcx]
    a = mask([(208,0),(319,0),(319,124),(273,132),(236,118),(210,81),(202,41)],2.2)
    right = right*(1-a)+patch*a
    dx,dy = [np.interp(f,[k[0] for k in TRACK],[k[i] for k in TRACK]) for i in (1,2)]
    q = dx/206
    move = aff(1+.015*q,.040*q,dx,.039*q,1-.012*q,dy)
    end = aff(1.015,.040,206,.039,.988,-28)
    near = warp(right,move)
    far = warp(left,move @ np.linalg.inv(end))
    # Blend in the broad gold wall common to both views. Pixels above the
    # first view or below the second must come from the other exposure.
    u,v,_ = np.linalg.inv(move) @ np.array([x.ravel(),y.ravel(),np.ones(x.size)])
    u,v = u.reshape(x.shape),v.reshape(x.shape)
    # Use the near exposure directly at the start and the far one at the end.
    split = np.interp(f,[215,218,226,245,255],[-55,-55,14,37,117])
    w = np.clip((u-split)/24,0,1)
    if f >= 249:
        w *= (255-f)/6
    a = w[:,:,None]
    return far*(1-a)+near*a
