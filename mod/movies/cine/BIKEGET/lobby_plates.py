"""Unoccupied views of the escape route, reconstructed from the original exposure."""
import numpy as np


def blend(left, right, weight):
    return left*(1-weight) + right*weight


def ascent(f, ff7, cut):
    # Locked camera: the distant landing is clear before the cart enters,
    # the near stair treads are clear after the scooter and cart have passed.
    x = np.arange(320)[None, :, None]
    return blend(ff7(430), ff7(401), np.clip((x-137)/18, 0, 1))


def descent(f, ff7, cut):
    # Both vehicles move down the picture. The far landing empties first.
    y = np.arange(224)[:, None, None]
    x = np.arange(320)[None, :, None]
    far = blend(ff7(455), ff7(431), np.clip((x-159)/9, 0, 1))
    # The uppermost doorway at right is occupied at f431. At the end the
    # cart is further down the ramp; its roof starts below the doorway.
    far = blend(ff7(455), far, np.clip((y-9)/8, 0, 1))
    return blend(far, ff7(431), np.clip((y-61)/9, 0, 1))


def corridor(f, ff7, cut):
    # Let the service door open in real time, then hold the last empty frame.
    # The camera and the motorcycle exhibit at left are stationary.
    return ff7(min(f, 466))


def cab_wall(f, ff7, cut):
    # The dark horizontal wall panels directly beside the cart in the approach.
    from PIL import Image, ImageFilter
    wall = Image.fromarray(ff7(466).astype(np.uint8)).crop((142, 1, 319, 125))
    return np.asarray(wall.resize((320, 224), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(1.1)))


def near_balustrade(frame, f):
    from PIL import Image, ImageDraw, ImageFilter
    m = Image.new("L", (320, 224))
    ImageDraw.Draw(m).polygon([(320, 41), (307, 57), (291, 91), (269, 127),
                               (267, 142), (269, 224), (320, 224)], fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(.65)), np.float32)/255


def doorway(frame, f):
    from PIL import Image, ImageDraw, ImageFilter
    m = Image.new("L", (320, 224))
    if f <= 475:
        # The stationary exhibit at left conceals the vehicles until they clear the jamb.
        ImageDraw.Draw(m).polygon([(0,0),(87,0),(87,101),(81,109),(78,118),(83,125),
                                   (81,141),(73,146),(50,149),(0,159)],fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(.65)), np.float32)/255


def display_case(f, ff7, cut):
    from PIL import Image, ImageFilter
    from gang import at_keys
    intact = ff7(363)
    if f <= 365:
        return intact
    # The surviving left pane, broken mullion and fallen fragments are visible
    # after the cart has cleared them; Jerry only crosses the right foreground.
    x = np.arange(320)[None,:,None]
    broken = blend(ff7(399), intact, np.clip((x-164)/22,0,1))
    backing = blend(intact,broken,np.clip((f-371)/7,0,1))
    img = ff7(f)
    matte = np.zeros((224,320),np.uint8)
    for rows in ([(366,(99,90,133,124)),(371,(88,70,141,137)),(377,(59,70,148,155)),
                  (382,(27,81,140,208)),(387,(-32,65,120,235)),(391,(-90,124,112,240)),
                  (394,(-175,190,61,236)),(395,(-200,225,0,240))],
                 [(366,(117,99,121,111)),(380,(122,95,140,120)),(385,(161,94,221,157)),
                  (390,(213,106,270,185)),(395,(216,121,292,224)),(400,(167,141,309,239))]):
        l,t,r,b = (int(v) for v in at_keys(rows,f,smooth=False))
        matte[max(0,t-3):min(224,b+4),max(0,l-3):max(0,min(320,r+4))] = 255
    a = np.asarray(Image.fromarray(matte).filter(ImageFilter.GaussianBlur(1.25)),np.float32)[:,:,None]/255
    return blend(img,backing,a)


def intact_glass(frame, f):
    a = np.zeros((224,320),np.float32)
    # Reflection left in the surviving pane after the incoming cart fractures its right half.
    width = round(np.interp(f,[369,374,378],[139,116,70]))
    a[25:121,:width] = .26
    from backs import ff7_frame
    return np.dstack((ff7_frame(363), a))


def gallery(f, ff7, cut):
    # The camera is locked on the poster and the second display. By f580
    # the scooter has cleared the foreground; the old bike is then only in
    # the black exit. Rebuild those narrow door slats from their clean sides.
    a = ff7(580).copy()
    for y in range(94,194):
        a[y,92:153] = np.linspace(a[y,90],a[y,155],61)
    return a


def launch_hall(f, ff7, cut):
    # The right-hand poster, marble plinth and flower trough are fixed to
    # the gallery. Restore the small patch the approaching rider occupied.
    a = ff7(587).copy()
    for y in range(111,190):
        a[y,15:63] = np.linspace(a[y,13],a[y,65],48)
    return a


def storm(f,ff7,cut):
    from PIL import Image
    # Clean high cloud above the rider. Follow the airborne pass with a
    # short pan across that cloud bank.
    x=round(84*(f-597)/12)
    im=Image.fromarray(ff7(609).astype(np.uint8))
    return np.asarray(im.crop((x,0,x+226,111)).resize((320,224),Image.Resampling.BICUBIC))


def overpass(f,ff7,cut):
    # Moving searchlights and the spectators below the viaduct stay live.
    # In the sky only, use unoccupied exposures on either side of the pass.
    from gang import at_keys
    a=ff7(f).copy()
    x,y,r=at_keys([(610,(-12,70,8)),(615,(29,74,15)),(620,(88,58,20)),
                   (626,(149,65,37))],f,smooth=False)
    yy,xx=np.mgrid[:224,:320]
    alpha=np.clip((1.20-(((xx-x)/(1.4*r))**2+((yy-y)/r)**2))/.20,0,1)[:,:,None]
    donor=ff7(626 if f<618 else 610)
    return blend(a,donor,alpha)


def parapet(frame,f):
    y,x=np.mgrid[:224,:320]
    return np.clip(y-(120-.35*x),0,1)
