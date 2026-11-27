"""The parked courtesy cart, the turntable behind it and the dolly onto the display."""
import math
import numpy as np

# Projected mark (centre of display, scale, camera roll) surveyed backwards
# from the held end of the pan. The foreground plinth moves faster than the wall.
PAN = [(139,-420,210,1.48,0),(176,-232,210,1.48,-3),(180,-147,200,1.48,-3),
       (183,-92,185,1.45,-.6),(186,-40,180,1.34,-.3),(189,10,177,1.25,-.9),
       (192,52,177,1.20,-1.2),(195,93,175,1.13,-1),(198,133,171,1.045,-.3),
       (201,155.3,170.2,1.008,0),(203,160,170,1,0),(214,160,170,1,0)]


def placement(f):
    return tuple(np.interp(f,[r[0] for r in PAN],[r[i] for r in PAN]) for i in range(1,5))


def empty(f, ff7, cut):
    # The two exposures clear opposite ends of the turntable. Extend the empty
    # wall and polished deck across the second, stationary motorcycle exhibit.
    x = np.arange(320)[None,:,None]
    a = np.clip((x-72)/6,0,1)
    import fleet
    stage = ff7(256)*(1-a) + ff7(359)*a
    from PIL import Image, ImageDraw, ImageFilter
    mask = Image.new("L",(320,224))
    ImageDraw.Draw(mask).polygon([(0,106),(31,105),(61,108),(73,102),(99,100),
                                  (143,94),(149,100),(136,126),(139,157),
                                  (132,173),(86,185),(44,188),(0,184)],fill=255)
    matte = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.3)),np.float32)/255
    yy,xx = np.indices((224,320))
    horizon = np.rint(128 + .041*xx).astype(int)
    wall = stage[np.clip(190-yy,12,96),xx] * .81
    # Sample the clear turntable at the same distance from its rear trim.
    column = 148 + np.abs((xx+11)%24-12)
    row = np.clip(yy-horizon+134, 0, 194)
    deck = stage[row,column]
    bare = np.where((yy < horizon)[...,None],wall,deck)
    stage = stage*(1-matte[...,None]) + bare*matte[...,None]
    stage = fleet.panel(stage,"cart",[(184,165),(216,167),(213,187),(181,185)],.76)
    return fleet.poster(stage, 203)


def reveal(f, ff7, cut, base=None):
    from PIL import Image, ImageDraw, ImageFilter
    if f >= 203:
        return empty(f,ff7,cut)
    if base is None:
        base = ff7(f)
    import fleet
    base = fleet.poster(base, f)
    if f < 177:
        return base
    x,y,s,roll = placement(f)
    angle = math.radians(roll)
    co,si = math.cos(angle)/s, math.sin(angle)/s
    # Inverse affine map from the moving picture onto the held turntable.
    matrix = (co,si,160-co*x-si*y,-si,co,170+si*x-co*y)
    src = Image.fromarray(empty(f,ff7,cut).astype(np.uint8))
    panel = src.transform((320,224),Image.Transform.AFFINE,matrix,Image.Resampling.BICUBIC)
    mask = Image.new("L",src.size)
    ImageDraw.Draw(mask).polygon([(-4,100),(49,96),(81,94),(116,94),(125,67),(139,56),(180,57),
                                  (185,109),(285,106),(293,128),(287,195),(-4,195)], fill=255)
    alpha = mask.filter(ImageFilter.GaussianBlur(1.5)).transform(src.size,Image.Transform.AFFINE,matrix,
                                                                 Image.Resampling.BILINEAR)
    a = np.asarray(alpha,np.float32)[:,:,None]/255
    return np.asarray(panel)*a + base*(1-a)


def parked(c, first, last):
    import vehicles
    from common import seen
    from contact import ground

    cart = c.prop(vehicles.cart, name="golf cart")
    for f in range(first,last+1):
        x,y,s,_ = placement(f)
        cart.key(f, pos=seen(c,f,x+12*s,y+2*s,300/(53*s)),rot=(0,0,-75),ease="linear")
    ground(c,cart,cart=True,lamp=False)
    return cart
