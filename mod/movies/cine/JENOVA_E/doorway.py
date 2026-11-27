"""The original tank wall, silver cover and foreground conduits during the handoff."""
from functools import lru_cache

import numpy as np


def mark(rows, f):
    a = np.asarray(rows, dtype=np.float32)
    return [float(np.interp(f, a[:, 0], col)) for col in a.T[1:]]


def remap(fr, x, y):
    import cv2
    return cv2.remap(fr, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def blend(fr, fill, coords, feather=1.8):
    import cv2
    mask = np.zeros(fr.shape[:2], np.float32)
    for points in coords:
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3), np.uint8)),
                            (0, 0), feather)[..., None]
    return fr + (fill-fr)*mask


def profile(f, ff7, cut):
    """Continue the wall panels behind just the hair, collar and hand at the door."""
    fr = ff7(max(f, 167))
    y, x = np.indices(fr.shape[:2], dtype=np.float32)
    shift, lift = mark([(165, -4, 4), (204, -2, 3), (248, 0, 0), (269, 14, -14)], f)
    head = np.array([(-36, 59), (24, 56), (74, 78), (88, 115), (94, 159),
                     (84, 182), (121, 204), (127, 245), (-36, 245)]) + (shift, lift)
    hand_y = np.interp(f, [165, 199, 241, 269], [184, 149, 133, 104])
    glove = [(136, 237), (143, hand_y+40), (151, hand_y+7), (168, hand_y-3),
             (187, hand_y+4), (199, hand_y+31), (165, hand_y+48), (171, 237)]
    # Exposed bays repeat along the wall. Repeat the actual dark louvers at
    # their original height; the chrome mannequin remains on its own plane.
    wall = remap(fr, 118+np.abs((x+27)%44-22), y)
    rear = remap(fr, 107+np.abs((x+5)%49-24), y)
    return blend(blend(fr, wall, [head]), rear, [glove])


# Head centre, width, and the two original handholds in native picture pixels.
PULL = [
    (285, 157, 56, 54, 198, 104, 113, 106),
    (289, 146, 57, 51, 183, 102, 115, 105),
    (294, 129, 66, 44, 178, 104, 130, 110),
    (299, 126, 63, 32, 207, 106, 153, 106),
    (303, 134, 66, 31, 210, 107, 166, 112),
    (307, 119, 66, 28, 204, 98, 153, 105),
    (311, 91, 75, 27, 179, 99, 142, 108),
    (314, 73, 82, 25, 164, 99, 133, 109),
]


# Follow the crown, right shoulder, hand, coat hem, lower plait, left shoulder
# and top of the plait around the entire performer in the rear-to-side orbit.
REAR = [
 (285, [(122,35),(178,34),(197,69),(198,98),(232,100),(246,113),(244,150),
        (218,164),(219,235),(97,235),(82,162),(75,147),(77,109),(110,96),(115,62)]),
 (289, [(126,38),(170,39),(182,75),(183,93),(207,93),(221,106),(214,145),
        (193,154),(204,239),(64,239),(78,162),(82,140),(82,101),(112,90),(118,62)]),
 (294, [(121,42),(150,43),(158,76),(166,88),(188,89),(202,99),(199,137),
        (179,150),(181,236),(-12,236),(-10,174),(34,140),(75,108),(103,68),(111,48)]),
 (299, [(111,43),(140,44),(150,72),(156,87),(189,87),(215,99),(221,119),
        (186,132),(185,235),(75,235),(76,138),(-11,177),(-11,104),(67,79),(97,52)]),
 (303, [(118,44),(146,47),(153,76),(158,84),(193,88),(214,95),(218,115),
        (181,135),(184,238),(76,238),(77,132),(-9,156),(-9,101),(71,79),(105,50)]),
 (307, [(99,48),(124,42),(134,66),(146,80),(195,80),(212,88),(217,103),
        (170,120),(161,241),(54,241),(73,135),(-12,180),(-12,128),(56,93),(85,55)]),
 (311, [(73,57),(94,52),(111,67),(121,77),(170,78),(190,86),(192,101),
        (142,117),(147,238),(48,238),(67,126),(-10,197),(-10,155),(40,110),(58,70)]),
 (314, [(55,64),(74,61),(91,73),(106,80),(155,87),(175,92),(173,106),
        (130,119),(142,239),(-10,239),(-10,201),(13,172),(33,124),(43,76),(47,70)]),
]


def rear_mask(f):
    rows = np.array([v for _,v in REAR], np.float32)
    times = [k for k,_ in REAR]
    return [np.array([[np.interp(f,times,axis) for axis in p] for p in rows.T.swapaxes(0,1)])]


def brush(contours):
    import cv2
    m = np.zeros((224,320),np.uint8)
    for pts in contours:
        cv2.fillPoly(m,[np.rint(pts).astype(np.int32)],255)
    return cv2.dilate(m,np.ones((5,5),np.uint8))


@lru_cache(maxsize=150)
def landmarks(ff7, f, kind):
    import cv2
    img = ff7(f).astype(np.uint8)
    occupied = brush(rear_mask(f) if kind=="rear" else throw_mask(f))
    grey = cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    pts, desc = cv2.SIFT_create(nfeatures=600, contrastThreshold=.009).detectAndCompute(grey,255-occupied)
    return img, occupied, np.array([p.pt for p in pts],np.float32), desc


def rebuild_wall(f,ff7,kind,candidates):
    """Accumulate exposed rock, grating and chrome from neighbouring camera positions."""
    import cv2
    src, occ, dstpts, desc=landmarks(ff7,f,kind)
    blur=cv2.GaussianBlur(occ.astype(np.float32)/255,(0,0),1.2)[...,None]
    base=cv2.inpaint(src,occ,5,cv2.INPAINT_TELEA).astype(np.float32)
    colors=np.zeros_like(base)
    total=np.zeros_like(blur)
    for n in sorted(set(candidates)-{f},key=lambda n:abs(n-f)):
        donor, mask, pts, raw=landmarks(ff7,n,kind)
        if raw is None or desc is None or min(len(desc),len(raw))<12:
            continue
        pairs=cv2.BFMatcher().knnMatch(raw,desc,k=2)
        matches=[a for a,b in pairs if a.distance<.76*b.distance]
        if len(matches)<8:
            continue
        p=np.array([pts[m.queryIdx] for m in matches])
        q=np.array([dstpts[m.trainIdx] for m in matches])
        mx,ok=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.4)
        if mx is None or ok.sum()<8 or not .55<np.linalg.det(mx[:,:2])<2.2:
            continue
        solid=cv2.erode(255-mask,np.ones((7,7),np.uint8))
        solid=cv2.warpAffine(solid,mx,(320,224)).astype(np.float32)/255
        weight=cv2.GaussianBlur(solid,(0,0),1.2)*solid*min(1,float(ok.sum())/26)/(1+.16*abs(n-f))
        sample=cv2.warpAffine(donor,mx,(320,224)).astype(np.float32)
        colors+=sample*weight[...,None]
        total+=weight[...,None]
    confidence=np.clip(total/.48,0,1)
    fill=base*(1-confidence)+colors/np.maximum(total,.0001)*confidence
    return src*(1-blur)+fill*blur


def pull(f,ff7,cut):
    return rebuild_wall(f,ff7,"rear",range(285,315,3))


def spark(f, ff7, cut):
    """The shoulder and sleeve at the extreme left pass out through the top of the insert."""
    fr = ff7(f)
    y, x = np.indices(fr.shape[:2], dtype=np.float32)
    dx, dy = mark([(315, 0, 0), (320, -13, -28), (326, -31, -71), (330, -48, -96)], f)
    shoulder = np.array([(-40,-40),(94,-40),(85,22),(144,15),(169,6),
                         (159,35),(99,58),(77,51),(51,73),(-40,82)]) + (dx,dy)
    fill = remap(ff7(329), x*.80+4, np.clip(y-dy*.18, 0, 223))
    return blend(fr, fill, [shoulder], 1.3)


WIDE = [(375, 113, 103, 16), (383, 122, 101, 16),
        (391, 124, 105, 15), (397, 125, 113, 14), (404, 124, 114, 14)]
THROW = [(405, 144, 125, 35), (408, 96, 124, 34),
         (411, 61, 159, 34), (414, 42, 190, 29),
         (417, 36, 190, 28), (421, 42, 211, 24),
         (425, 68, 223, 21), (430, 104, 231, 18), (437, 146, 246, 13)]


def throw_mask(f):
    if f<405:
        cx,cy,w=mark(WIDE,f)
        return [[(cx-10,cy-12),(cx+13,cy-12),(cx+18,cy+1),(cx+40,cy+5),
                 (cx+42,cy+19),(cx+19,cy+19),(cx+26,187),(cx+3,201),
                 (cx-38,218),(cx-36,194),(cx-19,cy+40),(cx-65,cy+64),
                 (cx-64,cy+54),(cx-12,cy+11)]]
    if f>444:
        return []
    cx,cy,w=mark(THROW,f)
    end,ey=mark([(405,165,246),(408,188,248),(411,285,234),(414,311,177),
                 (417,314,179),(421,319,180),(425,219,237),(430,146,248),
                 (437,171,250)],f)
    body=[(cx-w*.75,cy-w*.75),(cx+w*.72,cy-w*.69),(cx+w*.99,cy+w*.5),
          (cx+w*1.3,238),(cx-w*2,238),(cx-w*1.8,cy+w*.55)]
    mane=[(cx-w*.72,cy-w*.65),(cx+w*.45,cy-w*.68),
          (end,ey-18),(end+8,ey+23),(cx+w,cy+30),(cx-w*.8,cy+14)]
    shoulder=[(cx-w*2.9,cy+13),(cx-w*.65,cy+8),(cx+w*.75,cy+37),
              (cx+w*.8,241),(cx-w*3.2,241)]
    # The loose top strands cross well above his head as the camera comes
    # round the wing. Trace the leading and trailing edges independently.
    ax,ay,bx,by,ex,ey,span = mark([
        (405,117,101,144,143,169,238,23), (408,80,99,133,143,188,236,23),
        (411,35,123,119,146,296,224,22), (414,-4,147,111,154,319,166,26),
        (417,-3,154,113,163,319,165,25), (421,0,161,117,186,317,170,26),
        (425,25,181,122,198,286,223,21), (430,72,199,110,211,159,238,13),
        (437,129,213,149,219,175,239,8)],f)
    swept=[(ax-14,ay+2),(ax+4,ay-6),(bx,by-14),(ex+4,ey-19),
           (ex+7,ey+span),(bx,by+span+12),(ax-14,ay+span+9)]
    if f>=425:
        dx,hy,wid=mark([(425,77,180,57),(430,114,185,44),(435,144,207,35),
                        (439,151,217,22),(444,159,225,15)],f)
        return [[(dx-wid,hy+1),(dx-wid*.35,hy-6),(dx+wid*.47,hy-2),
                 (dx+wid,hy+7),(dx+wid+2,232),(dx-wid-6,232)],swept]
    return [body,mane,shoulder,swept]


def extend_surface(fr, occupied, slope):
    """Continue the glass vertically or the moving cover parallel to its ribs."""
    import cv2
    y,x=np.indices(occupied.shape,dtype=np.float32)
    sx=x-slope*(y-112)
    plate=remap(fr,sx,y)
    blocked=cv2.remap(occupied,sx,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)>0
    rows=np.indices(blocked.shape)[0]
    high=np.maximum.accumulate(np.where(blocked,-1,rows),axis=0)
    low=np.minimum.accumulate(np.where(blocked,224,rows)[::-1],axis=0)[::-1]
    high=np.where(high<0,np.minimum(low,223),high)
    low=np.where(low>223,high,low)
    col=np.arange(320)[None,:]
    t=np.clip((rows-high)/np.maximum(1,low-high),0,1)[...,None]
    filled=plate[high,col]*(1-t)+plate[low,col]*t
    return remap(filled,x+slope*(y-112),y)


def throw(f,ff7,cut):
    if f>=414:
        fr=ff7(f)
        y,x=np.indices(fr.shape[:2],dtype=np.float32)
        cx,r,top=mark([(414,151,84,17),(421,160,68,23),(430,161,52,29),
                       (437,158,47,30),(447,159,42,34)],f)
        # At f430 the wall lamps are still off and the plait has dropped
        # beneath the glass. Later frames reveal the lower plinth. Match
        # the light from each side of the moving matte before combining.
        if f<425:
            donor=remap(ff7(430),161+(x-cx)*52/r,29+(y-top)*52/r)
        else:
            donor=remap(ff7(447),159+(x-cx)*42/r,34+(y-top)*42/r)
        import cv2
        shapes=throw_mask(f)
        occupied=brush(shapes)
        # The cover sheds light only where it passes. Use the original
        # per-column exposure on the tank and its two banks of lamps.
        glass=extend_surface(fr,occupied,0)
        cover=extend_surface(fr,occupied,.69)
        edge=np.clip((x-(206-0.61*(y-165)))/13,0,1)
        edge*=np.clip((420-f)/4,0,1)
        expected=glass+(cover-glass)*edge[...,None]
        # Borrow fine detail from the later exposure, on the diffuse light
        # of the surface it replaces. Low frequencies flow across the hole.
        blur=cv2.GaussianBlur(donor,(0,0),4)
        detail=np.clip((donor+12)/(blur+12),.68,1.40)
        fill=expected*(.55+.45*detail)
        return blend(fr,fill,shapes,2.2)
    if f<405:
        donors=range(375,405,4)
    else:
        donors=[405,408,411,413,414,417,420,425,430,435,439,443]
    return rebuild_wall(f,ff7,"throw",donors)


def tank_rim(frame, f):
    y,x=np.indices(frame.shape[:2],dtype=np.float32)
    # The column foot narrows into the distance. Its front lip crosses the
    # worker's boots while the chrome cover lifts behind it.
    bound=np.interp(x,[0,112,121,142,177,198,319],[262,232,195,174,163,157,153])
    return np.clip((y-bound)/2,0,1)
