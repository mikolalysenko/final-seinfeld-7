"""The display breaks in front of the cart, with the scooter behind the flying pane."""
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from lobby_plates import blend, intact_glass
from gang import at_keys

# Bounds of the old vehicles including the rider's hair, front lights and shadows.
CART=[(365,(96,88,130,124)),(371,(84,62,145,136)),(377,(46,48,155,166)),
      (382,(13,71,140,213)),(386,(-30,64,127,240)),(389,(-50,68,108,242)),
      (392,(-83,99,92,238)),(395,(-104,150,50,238)),(397,(-130,184,24,239)),
      (399,(-140,227,-4,243))]
RIDER=[(366,(94,88,126,127)),(372,(112,81,140,134)),(376,(132,80,164,136)),
       (380,(162,82,200,147)),(383,(182,90,230,155)),(386,(202,90,250,165)),
       (389,(211,89,265,188)),(392,(217,93,277,211)),(395,(210,104,291,237)),
       (398,(184,105,307,242)),(400,(147,123,315,243))]

# The near blue rectangle rotates as it crosses the scooter's path.
PANE=[(373,[(126,57),(144,51),(153,67),(137,74)]),
      (376,[(123,47),(174,40),(183,65),(145,83)]),
      (380,[(144,81),(205,60),(244,91),(178,125)]),
      (383,[(188,137),(246,116),(312,143),(275,177)]),
      (386,[(247,127),(293,119),(340,148),(308,171)]),
      (389,[(275,166),(325,152),(367,186),(302,201)]),
      (391,[(325,192),(370,179),(397,212),(355,229)])]


def pane(f):
    m=Image.new('L',(320,224))
    if PANE[0][0]<=f<=PANE[-1][0]:
        row=at_keys([(k,tuple(n for pt in pts for n in pt)) for k,pts in PANE],f,smooth=False)
        ImageDraw.Draw(m).polygon(list(zip(row[::2],row[1::2])),fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(.7)),np.float32)/255


def plate(f,ff7,cut):
    from fleet import glass_frame
    original = ff7
    ff7 = lambda n: glass_frame(original(n), n)
    if f<=365:return ff7(363)
    x=np.arange(320)[None,:,None]
    broken=blend(ff7(399),ff7(363),np.clip((x-143)/12,0,1))
    clean=blend(ff7(363),broken,np.clip((f-370)/8,0,1))
    m=Image.new('L',(320,224))
    for bounds in (CART,RIDER):
        l,t,r,b=at_keys(bounds,f,smooth=False)
        ImageDraw.Draw(m).rectangle((l,t,r,b),fill=255)
    a=np.asarray(m.filter(ImageFilter.GaussianBlur(1)),np.float32)/255
    return blend(ff7(f),clean,(a*(1-pane(f)))[:,:,None])


def glass(frame,f):
    from fleet import window_reference
    over=intact_glass(frame,f)
    over[:,:,:3] = window_reference()[1]
    a=pane(f)
    from fleet import glass_frame
    over[:,:,:3]=blend(over[:,:,:3], glass_frame(frame.astype(np.float32),f),a[:,:,None])
    over[:,:,3]=np.maximum(over[:,:,3],a)
    return over
