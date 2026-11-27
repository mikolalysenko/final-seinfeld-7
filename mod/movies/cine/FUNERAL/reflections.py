"""The original lake and its crystal-tree reflections, in the moving native camera."""
import cv2
import numpy as np
from gang import at_keys


def _sample(a,x,y):
    return cv2.remap(a,x.astype(np.float32),y.astype(np.float32),cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def _fold(x,width):
    return width-np.abs(x%(2*width)-width)


def shoreline(f,ff7,cut):
    if f<=2:return ff7(f)
    from PIL import Image
    from fs7.cine import clean

    native=ff7(f)
    y,x=np.mgrid[:224,:320].astype(np.float32)
    # At f269 the right-hand grove is completely clear above the water. Carry
    # that exposure on its own plane as the lens drops from her face to the bank.
    horizon=at_keys([(2,-180),(45,-152),(75,-107),(96,-66),(116,-31),(137,6),
                     (161,48),(175,67),(183,78),(198,94),(208,104),(215,109),(229,115),(239,116),(269,116)],f,smooth=False)
    last=ff7(269)
    tx=181+_fold(x-181+(269-f)*.18,136)
    trees=_sample(last,tx,y-horizon+116)
    # The open wedge above the pair at f112 contains the actual dancing
    # reflections of the trunks. Unfold this surface in perspective as the
    # camera drops; its ripple detail travels more slowly at the shore.
    source=ff7(112)
    d=np.maximum(0,y-horizon)
    wx=144+_fold((x-144)*(.6+70/(68+d))+(f-112)*.46,171)
    wy=4+_fold((d*.67)+(x-160)*.06+f*.16,56)
    water=_sample(source,wx,wy)
    # Keep all the unoccluded original moving water, tree trunks and ripples.
    # Chromatic and silhouette masks also catch the blond tips, bare arms and
    # reflections the segmentation loses in the first and last few frames.
    path=clean.cache_dir(cut)/'mask'/f'{f:04d}.png'
    mask=np.asarray(Image.open(path).convert('L')).copy()
    r,g,b=native.transpose(2,0,1)
    box=at_keys([(2,(0,0,319,224)),(90,(0,0,295,224)),(160,(0,0,318,224)),
                 (220,(0,0,319,224)),(269,(0,0,319,224))],f,smooth=False)
    left,top,right,bottom=box
    in_box=(x>=left)&(x<=right)&(y>=top)&(y<=bottom)
    costume=((r>b*.99)&(r>g*.88))|((b<87)&(b<r*1.32)&(g<88))
    mask[in_box&costume]=255
    mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    if f>=156:
        # Rim-lit hair and its reflected edge turn the same blue as the
        # trunks. Carry the full outline at the back of his head and shoulder.
        cv2.ellipse(mask,(200,204),(158,43),-4,0,360,255,-1)
        col=at_keys([(156,41),(185,73),(220,94),(269,112)],f,smooth=False)
        cv2.ellipse(mask,(round(col),41),(46,48),-7,0,360,255,-1)
    alpha=(cv2.GaussianBlur(mask,(0,0),2.4).astype(np.float32)/255)[:,:,None]
    fade=at_keys([(2,.005),(8,.08),(16,.29),(24,.54),(32,.78),(40,.96),(44,1)],f,smooth=False)
    # The bright and dark patches on this exposure are the reflected light,
    # independent of the moving bodies. Carry their low frequencies across
    # each hole and lay the travelling photographed surface detail over them.
    wet=(y>=horizon+2)&(b>1.22*r)&(b>1.10*g)&(mask<20)
    weight=wet.astype(np.float32)
    local=cv2.GaussianBlur(weight,(0,0),24)
    mean=cv2.GaussianBlur(native*weight[:,:,None],(0,0),24)/np.maximum(.001,local[:,:,None])
    broad=cv2.GaussianBlur(weight,(0,0),54)
    ambient=cv2.GaussianBlur(native*weight[:,:,None],(0,0),54)/np.maximum(.001,broad[:,:,None])
    blend=np.clip(local/.17,0,1)[:,:,None]
    light=mean*blend+ambient*(1-blend)
    broad_ok=np.clip(broad/.05,0,1)[:,:,None]
    light=light*broad_ok+np.array([54,86,186])*fade*(1-broad_ok)
    texture=water-cv2.GaussianBlur(water,(0,0),6)
    water=np.clip(light+texture*.53*fade,0,255)
    w=np.clip((y-horizon+1.5)/3,0,1)[:,:,None]
    empty=trees*fade*(1-w)+water*w
    return native*(1-alpha)+empty*alpha


def water_light(f,ff7,cut):
    # The light above the submerged figure and the lens flares belong to the
    # moving surface. Clean its silhouette from adjoining exposures.
    from fs7.cine import clean
    global _water
    if _water is None or _water[0] is not ff7:
        _water=(ff7,clean.frames(cut,ff7))
    return _water[1][f-cut.first]


_water=None
