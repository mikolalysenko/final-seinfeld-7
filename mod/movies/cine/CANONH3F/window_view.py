"""Pitt's marks and the native office camera move through the window bays."""
import numpy as np

# Native frame, head centre/top, shoulder width, coat width, hem, feet.
MARKS = [(0,187,45,38,41,166,229),(7,190,42,39,43,172,232),
         (15,199,36,40,43,185,237),(22,206,32,40,44,191,243),
         (31,218,27,40,42,194,248),(39,227,23,39,40,201,255),
         (45,230,19,35,37,212,261),(52,238,18,34,35,213,265),
         (59,244,18,31,34,218,269)]


def at(rows,f):
    return [np.interp(f,[r[0] for r in rows],[r[j] for r in rows]) for j in range(1,len(rows[0]))]


def old_coat(f,margin=0):
    from PIL import Image,ImageDraw,ImageFilter
    x,top,shoulder,coat,hem,_ = at(MARKS,f)
    head=17+f*.08
    # As the camera reaches his side the face projects toward screen-left.
    skew=-f*.10
    verts=[(x+skew-head,top),(x+skew+head,top-1),(x+skew+head+2,top+32),
           (x+shoulder+2,top+48),(x+coat+3,hem),(x+coat,223),
           (x-coat,223),(x-coat-5,hem),(x-shoulder-2,top+51),(x+skew-head,top+32)]
    image=Image.new('L',(320,224))
    ImageDraw.Draw(image).polygon(verts,fill=255)
    if margin: image=image.filter(ImageFilter.MaxFilter(1+2*margin))
    return np.asarray(image)


def chairs(frame,f):
    # Only the dark rounded chair backs in front of the office window cross
    # the coat. Trace the arc in native screen coordinates at each camera mark.
    from PIL import Image,ImageDraw,ImageFilter
    rows=[(0,69,199,99,177,134,169,170,168,220,169,268,172,320,177),
          (8,12,198,48,178,87,168,145,171,199,178,239,193,268,224),
          (15,-20,172,21,165,65,166,108,170,160,176,199,188,219,224),
          (23,-20,169,7,170,42,172,79,177,117,183,142,197,152,224),
          (31,-28,202,-4,192,23,185,60,179,105,178,171,179,320,186),
          (39,-18,197,0,195,40,188,75,183,128,182,194,187,254,224),
          (45,-24,214,5,201,43,197,83,193,121,193,165,204,174,224),
          (52,-20,220,0,216,22,211,43,209,69,209,93,218,100,224),
          (59,-50,224,-44,224,-40,224,-34,224,-27,224,-20,224,-15,224)]
    pts=list(zip(*[iter(at(rows,f))]*2))
    mask=Image.new('L',(320,224))
    ImageDraw.Draw(mask).polygon(pts+[(pts[-1][0],224),(pts[0][0],224)],fill=255)
    # The actual lip has a subtle highlight. Color gates the matte in the
    # strip around the approximate line so that light clothing never returns.
    # Inside the chair, including its pure black pixels, the entire layer is
    # opaque. Use colour only along the traced contour where the coat meets it.
    solid=np.asarray(mask.filter(ImageFilter.MinFilter(11)).filter(ImageFilter.GaussianBlur(.5)),np.float32)/255
    edge=np.asarray(mask.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(.7)),np.float32)/255
    rgb=frame.astype(np.float32)
    neutral=np.clip((5+rgb[:,:,0]-rgb[:,:,1]*.90)/4,0,1)
    dark=np.clip((78-rgb.max(axis=2))/19,0,1)
    return np.maximum(solid,edge)*neutral*dark


# Fit of the office beams between f0 and each camera station.
WINDOW_MOVE = [
    (0,1.00000,0.00000,0.000,0.000),
    (5,1.01812,-0.00906,-8.021,-2.651),
    (10,1.03128,-0.02119,-15.580,-5.775),
    (15,1.04113,-0.03741,-23.122,-9.587),
    (20,1.05190,-0.05104,-31.748,-12.713),
    (25,1.06159,-0.07024,-40.896,-16.852),
    (30,1.06162,-0.09152,-49.143,-21.327),
    (35,1.06130,-0.11450,-58.450,-25.965),
    (40,1.05882,-0.14126,-68.389,-31.664),
    (45,1.04977,-0.16603,-78.040,-36.752),
    (50,1.04192,-0.19340,-88.887,-42.836),
    (55,1.03205,-0.22307,-99.459,-49.792),
    (59,1.02775,-0.24661,-108.831,-55.574),
]


def camera_map(f):
    a,b,x,y=at(WINDOW_MOVE,f)
    return np.array(((a,b,x),(-b,a,y),(0,0,1)))


def view(f,ff7,cut):
    from PIL import Image,ImageFilter
    native=ff7(f).astype(np.uint8)
    # The same window bays move behind the coat. Work from farther exposures
    # first and give nearby, well registered patches the last say.
    cover=Image.fromarray(old_coat(f,3)).filter(ImageFilter.GaussianBlur(1.4))
    yy,xx=np.mgrid[:224,:320]
    shift=round(np.interp(f,[0,30,59],[128,145,155]))
    patch=native[yy,np.maximum(0,xx-shift)].astype(np.float32)
    for g in sorted((0,7,14,21,29,38,45,52,59),key=lambda k:-abs(k-f)):
        if abs(g-f)<4:continue
        inv=(camera_map(g)@np.linalg.inv(camera_map(f)))[:2].flatten()
        donor=Image.fromarray(ff7(g).astype(np.uint8))
        donor=donor.transform((320,224),Image.Transform.AFFINE,inv,Image.Resampling.BICUBIC)
        valid=255-old_coat(g,6)
        valid[chairs(ff7(g).astype(np.uint8),g)>.01]=0
        valid[145:,265:]=0  # the telephone on the desk has foreground parallax
        weight=Image.fromarray(valid).filter(ImageFilter.GaussianBlur(1.6))
        a=np.asarray(weight.transform((320,224),Image.Transform.AFFINE,inv,
                                      Image.Resampling.BILINEAR),np.float32)[:,:,None]/255
        patch=patch*(1-a)+np.asarray(donor)*a
    a=np.asarray(cover,np.float32)[:,:,None]/255
    return native*(1-a)+patch*a


_BLAST = {}


def blast(f,ff7,cut):
    from PIL import Image,ImageDraw,ImageFilter
    source=ff7(f).astype(np.float32)
    # The volley lights the ceiling and illuminates the desk below the window.
    # Continue the current frame's smoke and desktop through the old silhouette.
    # On the white flash the entire front of the office disappears into the fire.
    k=at([(135,156,88,192,213),(136,154,68,201,218),(138,155,68,211,215),
          (141,149,86,214,219),(144,145,87,216,221),(147,144,95,214,218)],f)
    x,top,r,bottom=k
    left=x-16
    pts=[(x+21,top),(r,top),(r+6,top+12),(r+12,top+25),(r+8,top+53),
         (x+31,top+72),(x+39,bottom),(left+2,bottom),(left+9,top+64),
         (left+3,top+49),(x-1,top+27),(x+14,top+16)]
    im=Image.new('L',(320,224));ImageDraw.Draw(im).polygon(pts,fill=255)
    mask=np.asarray(im.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(1.5)),np.float32)/255
    patch=source.copy()
    for y,row in enumerate(mask):
        which=np.flatnonzero(row>.002)
        if not len(which):continue
        l,r=which[0],which[-1]
        # Preserve texture along each boundary rather than smearing from a single pixel.
        u=np.linspace(0,1,r-l+1)
        ix=np.minimum((u*(r-l+1)).astype(int),20)
        left_edge=source[y,np.maximum(0,l-2-ix)]
        right_edge=source[y,np.minimum(319,r+2+ix[::-1])]
        w=(u*u*(3-2*u))[:,None]
        patch[y,l:r+1]=left_edge*(1-w)+right_edge*w
    if f >= 144:
        # The glass flashes white. A clear exposure of the same drifting fire
        # fills the pale afterimage without extending the table or Pitt into it.
        donor=ff7(148).astype(np.float32)
        weight=np.clip((source.max(axis=2)-135)/90,0,1)[:,:,None]
        patch=patch*(1-weight)+donor*weight
    result=source*(1-mask[:,:,None])+patch*mask[:,:,None]
    _BLAST[f]=result
    return result


def desk(frame,f):
    # The laptop and desk edge cross Pitt's lower body during the flash.
    from PIL import Image,ImageDraw,ImageFilter
    im=Image.new('L',(320,224))
    ImageDraw.Draw(im).polygon([(0,165),(78,165),(108,156),(126,149),
                                (137,150),(131,160),(159,161),(161,180),
                                (149,195),(0,202)],fill=255)
    # The polished desktop extends right across the shot. Its rim and
    # reflection belong in front of the figure, beyond the small serving tray.
    ImageDraw.Draw(im).polygon([(0,162),(76,164),(132,163),(180,164),
                                (217,160),(255,153),(319,144),(319,224),(0,224)],fill=255)
    alpha=np.asarray(im.filter(ImageFilter.GaussianBlur(.75)),np.float32)/255
    return np.dstack((_BLAST[f],alpha))


def brow_shadow(frame,f):
    # Incoming shell light grazes his eyes from the side, below the brow.
    y,x=np.mgrid[:224,:320]
    fall=np.clip((139-y+.07*(x-160))/116,0,1)
    a=.78*fall*fall*(3-2*fall)
    tint=np.zeros((224,320,3),np.float32)+[9,8,5]
    return np.dstack((tint,a))
