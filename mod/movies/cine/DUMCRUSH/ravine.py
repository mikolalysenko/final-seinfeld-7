"""Clean exposures of the tilted Mideel bank as the wheelchair comes off the bridge."""
import numpy as np
from PIL import Image,ImageDraw,ImageFilter

# Inverse homographies into the intact and cleared views of the bank.
CAMERA = [
    (180,
     1, 0, -0, -0, 1, 0, -0, 0,
     1.088826, 0.4337741, 19.80182, 0.1271729, 1.04834, 182.1556, 0.0011689, 8.87e-05),
    (183,
     0.9831917, -0.0653851, -1.170227, 0.0086691, 1.015191, -15.20792, -0.0001758, -8.15e-05,
     0.0410248, -16.31433, 210.2967, 0.0211058, -8.412569, 108.4522, 0.0001915, -0.0775269),
    (186,
     0.986637, -0.1393536, -1.510531, 0.040201, 1.05318, -34.85251, -0.0002677, -0.0001961,
     1.072003, 0.3334156, 3.394346, 0.0772813, 1.081119, 152.8361, 0.0007936, -0.0001043),
    (189,
     1.023721, -0.1690529, -11.10573, 0.0673404, 1.120078, -52.27132, -0.0004203, -5.2e-05,
     0.7846106, 0.1897143, 52.36742, -0.1977511, 0.7554557, 203.7561, 0.0001567, -2.63e-05),
    (192,
     1.229044, -0.1870261, -47.37068, 0.1582587, 1.273165, -89.26267, -0.0003458, 0.0001159,
     1.108787, 0.2412934, 6.309473, -0.138673, 0.9738909, 197.6931, 0.0006922, 0.0001314),
    (195,
     0.9636664, -0.3241951, 4.251992, 0.1137794, 1.146283, -79.7206, -0.0007163, -0.0001571,
     1.022352, 0.3358265, 7.126638, -0.1639679, 1.047503, 179.8529, 0.0003011, 0.0006069),
    (198,
     0.5725155, -0.2860987, 27.28948, -0.0980862, 0.6660493, -0.0652525, -0.0016052, -0.0006399,
     0.9568754, 0.0838994, 15.1725, -0.1622756, 0.9302492, 162.5848, 9.13e-05, -0.0001715),
    (201,
     0.8476232, -0.3426829, 16.72381, 0.1228765, 1.127964, -95.35928, -0.0011818, 0.0001079,
     0.9177534, 0.1987126, 11.80787, -0.1819327, 1.022875, 149.2951, -0.0001582, 0.0003487),
    (204,
     0.8559178, -0.3712514, 20.33736, 0.1305899, 1.149447, -107.0939, -0.0012421, 0.0002398,
     0.882784, -0.0141644, 16.5189, 0.1773543, 0.8629702, -13.46095, 0.0009036, -0.0003075),
    (207,
     1.041151, -0.0818616, 1.258703, -0.0273701, 1.024674, -22.13311, 0.0003814, 0.0001864,
     1.031592, -0.7450824, 0.2650884, 0.0409911, 0.721868, 68.33916, 0.0002872, -0.0041711),
    (210,
     0.8786523, -0.402337, 30.30739, 0.1670191, 1.120555, -136.5884, -0.0012766, 0.0004051,
     0.8844061, -0.016212, 5.645269, 0.0506318, 0.8625718, -7.449061, -0.0004909, -0.0007863),
    (213,
     0.8981643, -0.3858287, 35.15109, 0.1665674, 1.108028, -149.9196, -0.0012689, 0.00059,
     0.9553781, -0.4179211, 9.074266, 0.0207642, 0.8344669, 46.04428, 4.01e-05, -0.0022556),
    (216,
     0.8874658, -0.333527, 39.19087, 0.1499349, 1.005904, -153.379, -0.0012947, 0.000604,
     0.9956571, -0.0008018, 1.091102, 0.0486179, 0.9858007, -8.727506, -8e-07, 1.94e-05),
    (219,
     0.8935997, -0.3170165, 45.75232, 0.1444125, 0.9781654, -165.7671, -0.0012763, 0.0006846,
     1.088877, 0.059572, -17.78791, 0.0257192, 1.1234, 13.14517, 4.72e-05, 0.0001292),
    (222,
     0.8926663, -0.298409, 50.92446, 0.1196444, 0.9378255, -171.9791, -0.0012955, 0.0007507,
     1.032414, 0.0188794, -6.576487, 0.0094161, 1.047212, 4.800264, 1.76e-05, 4.01e-05),
    (224,
     0.8691089, -0.3114033, 59.5444, 0.1139583, 0.8967658, -176.0329, -0.0012828, 0.0006462,
     1, -0, 0, -0, 1, 0, -0, 0),
]


def project(image,matrix,mask=False):
    return np.asarray(image.transform((320,224),Image.Transform.PERSPECTIVE,tuple(matrix),
                     Image.Resampling.BILINEAR if mask else Image.Resampling.BICUBIC))


def bank(f,ff7,cut):
    from gang import at_keys
    native=ff7(f)
    if f==224:return native
    a,b=np.split(np.array(at_keys([(r[0],r[1:]) for r in CAMERA],f,smooth=False)),2)
    early=Image.fromarray(ff7(180).astype(np.uint8))
    late=Image.fromarray(ff7(224).astype(np.uint8))
    # The small chair in the early view is gone in the late view. Both
    # exposures contribute architecture as the camera rolls down the bank.
    validity=Image.new('L',early.size,255)
    ImageDraw.Draw(validity).rectangle((132,66,205,128),fill=0)
    wt=project(validity.filter(ImageFilter.GaussianBlur(2)),a,True).astype(float)/255
    far_ok=project(Image.new('L',late.size,255),b,True).astype(float)/255
    near=project(early,a)
    far=project(late,b)
    u=np.clip((f-194)/22,0,1)
    wa=wt*(1-u*.82)
    wb=far_ok*(1-wa)
    alpha=(wa+wb)[:,:,None]
    patch=(near*wa[:,:,None]+far*wb[:,:,None])/np.maximum(.001,alpha)
    # An extreme perspective may uncover a narrow strip outside both
    # exposures. Continue the green cliff texture in those underscan regions.
    yy,xx=np.mgrid[:224,:320]
    fill=np.asarray(early)[125+yy%85,13+xx%65]
    patch=patch*np.minimum(1,alpha*6)+fill*(1-np.minimum(1,alpha*6))
    # Only reconstruct the silhouettes. The rail, dust, falling beams and
    # the gaps between people remain in their actual time-varying positions.
    import cv2
    from fs7.cine import clean
    from gang import at_keys
    mask=np.array(Image.open(clean.cache_dir(cut)/'mask'/f'{f:04d}.png').convert('L'))
    # During the release SAM loses the seated rider and parts of the tyre.
    # Their small keyed ellipses track the physical objects through the dust.
    extra=Image.fromarray(mask)
    draw=ImageDraw.Draw(extra)
    for rows in (
        [(180,165,93,8,10),(188,168,99,9,13),(195,170,108,17,20),(200,170,134,18,23),
         (205,160,168,22,31),(209,153,211,32,43),(215,145,286,36,46),(224,145,370,35,42)],
        [(180,176,103,7,8),(188,173,113,8,8),(195,179,125,14,14),(200,190,145,21,22),
         (205,216,160,29,32),(209,250,167,53,53),(212,281,181,64,62),
         (215,326,204,68,70),(219,394,247,76,81),(224,453,300,77,85)],
        [(180,147,90,6,10),(190,148,102,7,12),(198,125,124,12,17),
         (202,107,130,17,21),(207,79,124,26,25),(212,59,140,35,29),
         (216,33,161,43,34),(221,-7,201,49,39),(224,-62,239,45,41)]):
        x,y,rx,ry=at_keys([(r[0],r[1:]) for r in rows],f,smooth=False)
        draw.ellipse((x-rx,y-ry,x+rx,y+ry),fill=255)
    mask=np.array(extra.filter(ImageFilter.MaxFilter(9)))
    # An edge-guided fill supplies the low frequencies of this exposure.
    # Registered untouched rock and sky supply the grain, without dragging
    # an entire distant roof through the collapsing bridge.
    im=native.astype(np.uint8)
    fill=cv2.inpaint(im,mask,5,cv2.INPAINT_TELEA).astype(np.float32)
    detail=patch-cv2.GaussianBlur(patch.astype(np.float32),(0,0),3.2)
    similarity=np.exp(-np.abs(fill-cv2.GaussianBlur(patch.astype(np.float32),(0,0),7)).mean(2)/36)
    patch=np.clip(fill+detail*(.28+.55*similarity[:,:,None]),0,255)
    cover=np.asarray(Image.fromarray(mask).filter(ImageFilter.GaussianBlur(.9)),np.float32)[:,:,None]/255
    return native*(1-cover)+patch*cover


def clinic(f,ff7,cut):
    from gang import at_keys
    # Frame the actual jungle and the walkway as their horizon rolls. The
    # open left span of the guardrail and its planks remain visible even
    # when the chair fills the middle and right of the original exposure.
    t=(f-150)/29
    yy,xx=np.mgrid[:224,:320]
    native=ff7(f).astype(np.float32)
    import cv2
    def sample(img, x, y):
        return cv2.remap(img,x.astype(np.float32),y.astype(np.float32),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)

    # The camera pitches up through the close shot. The final exposure shows
    # the entire upper canopy after the original riders drop below it; the
    # first exposure supplies the higher sky and the wooden bridge.
    first=ff7(150).astype(np.float32)
    last=ff7(179).astype(np.float32)
    def fold(x, width):
        return width-np.abs(x%(2*width)-width)
    # Build the tree line in the coordinates of the final photograph. Its
    # upper 43 rows and the banks on either side of the woman's head are clear.
    far_x=xx+(1-t)*7
    far_y=yy-(1-t)*(58-.06*(xx-160))
    canopy=sample(last,far_x,far_y)
    bank=sample(last,8+fold(far_x-8,75),47+fold(far_y-47,68))
    other=sample(last,239+fold(far_x-239,76),41+fold(far_y-41,54))
    mix=np.clip((far_x-126)/63,0,1)[:,:,None]
    bank=bank*(1-mix)+other*mix
    clear=np.clip((far_y-39)/12,0,1)*np.clip((far_x-70)/19,0,1)*np.clip((246-far_x)/19,0,1)
    clear=np.maximum(clear,np.clip((far_y-103)/14,0,1))
    canopy=canopy*(1-clear[:,:,None])+bank*clear[:,:,None]
    clouds=sample(first,246+fold(xx-246,72),np.clip(yy-34*t,0,50))
    weight=np.clip((far_y+3)/10,0,1)[:,:,None]
    sky=clouds*(1-weight)+canopy*weight
    # The lower edge of the far jungle meets the walkway. Reproject an
    # unobscured side span along the native rail's rising perspective.
    rail_y=156+58*t-(.16+.20*t)*xx
    sx=fold(xx,65)
    rail=sample(first,sx,yy-rail_y+156-.16*sx)
    w=np.clip((yy-rail_y+7)/11,0,1)[:,:,None]
    # The near deck fills the gap below the parapet. The last exposure
    # offers a long clear run of its timbers on the lower right.
    dx=280+fold(xx-280,38)
    dy=yy-rail_y+139-.29*(dx-249)
    deck=sample(last,dx,159+fold(dy-159,57))
    deck_w=np.clip((yy-rail_y-24)/15,0,1)[:,:,None]
    rail=rail*(1-deck_w)+deck*deck_w
    patch=sky*(1-w)+rail*w
    hulls=[(150,[(39,0),(103,0),(164,13),(208,4),(247,27),(266,96),(301,134),(313,224),
                 (61,224),(61,135),(89,103),(75,38)]),
           (165,[(0,65),(69,63),(141,72),(141,29),(200,17),(239,63),(274,147),(305,224),
                 (47,224),(39,147),(64,116),(0,83)]),
           (179,[(-38,118),(68,105),(115,122),(109,60),(153,43),(203,70),(246,131),(279,224),
                 (-40,244),(-39,193),(-38,158),(-37,134)])]
    row=at_keys([(k,tuple(n for p in pts for n in p)) for k,pts in hulls],f,smooth=False)
    matte=Image.new('L',(320,224))
    ImageDraw.Draw(matte).polygon(list(zip(row[::2],row[1::2])),fill=255)
    mask=np.asarray(matte.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(2)),np.float32)[:,:,None]/255
    return native*(1-mask)+patch*mask
