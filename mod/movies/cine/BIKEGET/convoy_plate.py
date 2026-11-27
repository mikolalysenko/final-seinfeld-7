"""Reconstruct the road behind the last vehicle from other exposures of the same bend."""
import cv2
import numpy as np
from gang import at_keys

# Native vehicle, including its riders, tyres and contact shadow. The truck
# passes out of the camera's field at the bend before the camera reaches it.
BOUNDS = [(682,(0,0,280,223)),(683,(0,0,218,212)),(684,(0,0,166,185)),
          (685,(0,14,135,176)),(687,(0,41,89,164)),(690,(0,61,64,160)),
          (694,(0,74,54,151)),(698,(0,88,59,148)),(702,(10,96,79,147)),
          (706,(35,101,95,150)),(710,(58,110,112,150)),(715,(70,111,109,147)),
          (720,(61,118,94,143)),(724,(63,119,93,142)),(729,(74,118,101,140)),
          (732,(85,118,102,138)),(733,(91,118,103,138))]


def mask(f):
    a=np.zeros((224,320),np.uint8)
    if f<=733:
        x,y,r,b=(round(n) for n in at_keys(BOUNDS,f,smooth=False))
        cv2.rectangle(a,(x-3,y-3),(r+3,b+3),255,-1)
    return a


class Bend:
    def __init__(self, ff7):
        self.frames={f:ff7(f).astype(np.uint8) for f in range(682,751)}
        self.masks={f:mask(f) for f in self.frames}
        sift=cv2.SIFT_create(nfeatures=900,contrastThreshold=.015)
        self.features={f:sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),255-self.masks[f])
                       for f,a in self.frames.items()}
        self.matcher=cv2.BFMatcher()

    def aligned(self,src,dst):
        a,da=self.features[src]
        b,db=self.features[dst]
        pairs=self.matcher.knnMatch(da,db,k=2) if da is not None and db is not None else []
        good=[row[0] for row in pairs if len(row)==2 and row[0].distance<.79*row[1].distance]
        if len(good)<6:return None
        p=np.float32([a[m.queryIdx].pt for m in good])
        q=np.float32([b[m.trainIdx].pt for m in good])
        mx,inliers=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.5)
        if mx is None or int(inliers.sum())<6:return None
        scale=np.hypot(mx[0,0],mx[0,1])
        if not .54<scale<1.85 or abs(mx[0,1])>.24:return None
        return mx

    def frame(self,f):
        base=self.frames[f]
        if f>733:return base
        # Fill only points hidden at the target exposure and visible in the
        # donor. A truck or rider can never be sampled into another frame.
        hole=self.masks[f]
        fallback=cv2.inpaint(base,hole,4,cv2.INPAINT_TELEA).astype(np.float32)
        sums=np.zeros_like(fallback)
        weights=np.zeros(hole.shape,np.float32)
        for d in (3,7,12,18,27,39,51):
            for g in (f-d,f+d):
                if g not in self.frames:continue
                mx=self.aligned(g,f)
                if mx is None:continue
                source=cv2.warpAffine(self.frames[g],mx,(320,224))
                valid=cv2.warpAffine(255-self.masks[g],mx,(320,224))
                # Give clean nearby exposures priority. A soft boundary keeps
                # the crossing lane stripe intact under temporal resampling.
                valid=cv2.erode(valid,np.ones((3,3),np.uint8)).astype(np.float32)/255
                weight=valid*(1/(1+d*.07)**2)
                sums+=source*weight[:,:,None]
                weights+=weight
        patch=np.divide(sums,weights[:,:,None],out=fallback.copy(),where=weights[:,:,None]>.001)
        alpha=cv2.GaussianBlur(hole,(0,0),1.15).astype(np.float32)[:,:,None]/255
        if f<=693:
            # The bonnet hides almost the full frame at the start. Use one
            # continuous clean exposure of this exact bend, registered to
            # the visible wall as it emerges. A single projection also keeps
            # the horizon continuous across the full width of the close pass.
            if not hasattr(self,'clear_bend'):
                self.clear_bend=self.frame(696).astype(np.uint8)
            mx=self.aligned(696,f)
            if mx is None:
                mx=np.array([[1,0,(f-696)*1.6],[0,1,(696-f)*.24]])
            road=cv2.warpAffine(self.clear_bend,mx,(320,224),borderMode=cv2.BORDER_REFLECT_101)
            t=float(np.clip((f-687)/6,0,1))
            t=t*t*(3-2*t)
            return road*(1-t)+(base*(1-alpha)+patch*alpha)*t
        return base*(1-alpha)+patch*alpha


_cache=None


def background(f,ff7,cut):
    global _cache
    if _cache is None or _cache[0] is not ff7:
        bend=Bend(ff7)
        _cache=(ff7,bend)
    return _cache[1].frame(f)
