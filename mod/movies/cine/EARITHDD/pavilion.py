"""Camera tilt through the pavilion, from its luminous crown to the kneeling figure."""
import cv2
import numpy as np
from gang import at_keys


def tilt(f,ff7,cut):
    a=ff7(f).astype(np.uint8)
    if f<=310:return a
    # Outline of the falling coat, with the thin blade below it. The woman
    # enters the bottom edge at 316; the two overlap as he reaches the dais.
    row=at_keys([(311,(145,6,164,102,170)),(313,(129,-20,177,107,157)),
                 (315,(130,-18,179,143,200)),(317,(126,7,183,161,222)),
                 (319,(119,-1,185,163,188)),(321,(115,22,194,170,163))],f,smooth=False)
    x0,y0,x1,y1,tip=row
    yy,xx=np.mgrid[:224,:320].astype(np.float32)
    cx=(x0+x1)/2
    # Coat width changes from shoulders to hem, while the vertical blade
    # retains its independent thin profile through the moving architecture.
    u=np.clip((yy-y0)/max(1,y1-y0),0,1)
    half=(x1-x0)*(.35+.22*u)
    mask=((yy>=y0-3)&(yy<=y1+2)&(np.abs(xx-cx)<half+4))
    mask|=(yy>=y0)&(yy<=tip+3)&(np.abs(xx-155)<5)
    if f>=315:
        top=at_keys([(315,219),(317,176),(319,141),(321,112)],f,smooth=False)
        mask|=(yy>=top)&(np.abs(xx-155)<np.minimum(29,(yy-top)*.7+9))
    mask=mask.astype(np.uint8)*255
    # Follow the native illumination down each side. Opposite sides of
    # the real shaft supply the vertical markings exposed beside the coats.
    edge=cv2.inpaint(a,mask,4,cv2.INPAINT_TELEA).astype(np.float32)
    dx=np.where(xx<cx,-1,1)*(half+9)
    tex=cv2.remap(a,xx+dx.astype(np.float32),yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    detail=tex.astype(np.float32)-cv2.GaussianBlur(tex,(0,0),4).astype(np.float32)
    patch=np.clip(edge+detail*.55,0,255)
    alpha=cv2.GaussianBlur(mask,(0,0),1.2).astype(np.float32)[:,:,None]/255
    return a*(1-alpha)+patch*alpha


def crown(f,ff7,cut):
    a=ff7(f)
    if f < 235:
        # The old figure's hair crosses the lower edge for three frames.
        # Repair just its warm silhouette, using the surrounding shaft light.
        rgb = a.astype(np.uint8)
        red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        y, x = np.ogrid[:224, :320]
        gold = (red > blue + 16) & (green > blue + 9) & (red > green + 3)
        mask = ((x > 82) & (x < 269) & (y > 100) & gold).astype(np.uint8)
        mask = cv2.dilate(mask, np.ones((11, 11), np.uint8)) * 255
        clean = cv2.inpaint(rgb, mask, 6, cv2.INPAINT_TELEA)
        alpha = cv2.GaussianBlur(mask, (0, 0), 1).astype(np.float32)[:, :, None] / 255
        return a * (1 - alpha) + clean * alpha
    if f<=237:return a
    # The light swells and the dark descending silhouette takes over. Replace
    # only its footprint with the unobstructed light immediately before it.
    width=at_keys([(237,1),(239,11),(242,23),(245,38),(248,49),(251,64),
                   (254,92),(255,107),(256,156),(257,216),(258,320)],f,smooth=False)
    y,x=np.mgrid[:224,:320]
    mask=np.maximum(np.abs(x-159)/width,np.abs(y-(105+(f-238)*1.5))/(width*.83))
    alpha=np.clip((1.16-mask)/.15,0,1)[:,:,None]
    clean=ff7(237)
    gain=min(1.35,1+(f-237)*.033)
    return a*(1-alpha)+np.minimum(255,clean*gain)*alpha
