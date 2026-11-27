"""Vandelay showroom graphics placed on the original sign faces, behind the CGI cast."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CREAM = (225, 212, 174)
NAVY = (26, 46, 68)
GOLD = (196, 149, 61)


@lru_cache(maxsize=None)
def artwork(kind):
    """Paint the three physical signs at print resolution before perspective filtering."""
    w, h = (480, 240)
    img = Image.new("RGB", (w, h), NAVY)
    d = ImageDraw.Draw(img)
    def line(text, x, y, size, color=CREAM):
        d.text((x, y), text, anchor="lm", font=ImageFont.load_default(size=size), fill=color,
               stroke_width=1, stroke_fill=color)
    if kind == "lobby":
        # The far right of the directory continues beyond the frame.
        mark = Image.open(Path(__file__).resolve().parents[3] / "graphics/source/vandelay/master-mark.png").convert("RGBA")
        mark.thumbnail((82, 82), Image.Resampling.LANCZOS)
        d.rounded_rectangle((16, 57, 105, 151), radius=5, fill=CREAM)
        img.paste(mark, (20, 62), mark)
        line("VANDELAY", 117, 88, 57)
        line("HQ", 118, 143, 61, GOLD)
        d.rectangle((18, 179, 462, 183), fill=GOLD)
        line("MOBILITY SHOWROOM", 22, 207, 36)
    elif kind == "poster":
        d.rectangle((0, 0, w, h), fill=(174, 164, 131))
        d.rectangle((12, 9, w-12, h-9), fill=NAVY)
        line("VANDELAY", 39, 129, 74)
        d.rectangle((40, 169, 439, 173), fill=GOLD)
        line("M O B I L I T Y", 44, 202, 38)
    elif kind == "cart":
        line("COURTESY", 26, 67, 83)
        line("CART", 27, 158, 106, GOLD)
    else:
        line("VANDELAY", 18, 102, 90)
        d.rectangle((19, 170, 462, 175), fill=GOLD)
        line("F L E E T   D I V I S I O N", 22, 207, 34)
    return img


def panel(frame, kind, quad, light=1.0):
    """Inverse-project a printed rectangle. Preserve some of the light across the substrate."""
    src = artwork(kind)
    uv = ((0,0),(src.width,0),(src.width,src.height),(0,src.height))
    rows, rhs = [], []
    for (x,y),(u,v) in zip(quad, uv):
        rows.extend(((x,y,1,0,0,0,-u*x,-u*y),(0,0,0,x,y,1,-v*x,-v*y)))
        rhs.extend((u,v))
    coeff = np.linalg.solve(rows,rhs)
    mapped = src.convert("RGBA").transform((320,224),Image.Transform.PERSPECTIVE,coeff,Image.Resampling.BICUBIC)
    rgba = np.asarray(mapped, np.float32)
    a = rgba[...,3:]/255
    # Low-frequency illumination only. The old lettering must not emboss the new sign.
    luma = Image.fromarray(np.asarray(frame).clip(0,255).astype(np.uint8)).convert("L")
    daylight = np.asarray(luma.filter(ImageFilter.GaussianBlur(9)), np.float32)
    shading = np.clip(.87 + daylight/370, .9, 1.17)[...,None]
    return frame*(1-a) + rgba[...,:3]*a*light*shading


def lobby(f, ff7, cut):
    return panel(ff7(0), "lobby", [(212,54),(329,37),(329,117),(212,116)], .80)


# Left edge, width and bottom of the illuminated hanging advertisement, in original pixels.
# The near edge is off screen at both ends of the camera pan.
POSTER = [(139,-27,155,87),(145,-18,150,91),(152,-8,146,94),(158,-16,145,94),
          (161,-21,145,94),(167,-28,143,95),(170,-24,142,95),(173,-13,140,97),
          (176,8,133,99),(180,52,129,102),(184,104,124,105),(188,155,118,107),
          (192,202,116,109),(196,242,112,110),(200,268,110,111),(203,275,109,111)]


def poster(frame, f):
    times = [k[0] for k in POSTER]
    x,w,b = [np.interp(f,times,[k[i] for k in POSTER]) for i in (1,2,3)]
    wall = [(x+(u-275)*w/109, b+(v-111)*w/109) for u,v in
            [(165,65),(273,58),(273,115),(165,121)]]
    # The opposite face is smoked glass: soften the back-reflected graphic
    # against its original panes rather than lining this bay with another poster.
    reflected = panel(frame, "glass", wall, .27)
    frame = reflected*.80 + frame*.20
    return panel(frame,"poster",[(x+2,b-w*.93),(x+w-2,b-w*.93),
                                 (x+w-2,b-2),(x+2,b-2)], .80)


@lru_cache(maxsize=1)
def window_reference():
    from backs import ff7_frame
    raw = ff7_frame(363).astype(np.float32)
    return raw, panel(raw,"glass",[(2,37),(140,42),(140,87),(2,86)], .74)


def glass_frame(frame, f):
    """The vinyl leaves with the broken pane. Keep highlights and flying shards in front."""
    raw, printed = window_reference()
    if f <= 371:
        return np.clip(frame + printed - raw, 0, 255)
    # Surveyed fracture through the wordmark. The left section stays in its
    # channel, while the right third rotates with the large escaping shard.
    edge = ((104,103,99,96) if f == 372 else
            (81,69,68,64) if f == 373 else (81,68,70,62))
    mask = Image.new("L", (320,224))
    ImageDraw.Draw(mask).polygon([(0,0),(edge[0],0),(edge[0],39),(edge[1],55),
                                  (edge[2],76),(edge[3],88),(0,88)], fill=255)
    a = np.asarray(mask.filter(ImageFilter.GaussianBlur(.45)), np.float32)[...,None]/255
    out = frame + a*(printed-raw)
    # Keep reflections in the stationary glass, even during the impact flash.
    if 372 <= f <= 378:
        # The old final two letters travel on this facet. Carry the corresponding
        # right-hand portion of the replacement transfer on that same facet.
        tracks = [
            ((99,42),(141,37),(147,78),(103,84)),
            ((98,47),(145,36),(155,72),(106,84)),
            ((97,45),(148,31),(162,65),(106,81)),
            ((101,42),(153,25),(171,57),(114,77)),
            ((106,39),(159,19),(181,50),(119,73)),
            ((111,39),(166,17),(190,45),(126,71)),
            ((119,45),(176,21),(200,44),(135,73)),
        ]
        # The far letters turn away from the lamps as the shard spins.
        quad = tracks[f-372]
        u = np.asarray(quad,float)
        full = (u[0]-(u[1]-u[0])*2.37,u[1],u[2],u[3]-(u[2]-u[3])*2.37)
        fly = panel(frame,"glass",full,.71-.075*(f-372))
        shard = Image.new("L",(320,224))
        ImageDraw.Draw(shard).polygon(quad,fill=255)
        alpha = np.asarray(shard.filter(ImageFilter.GaussianBlur(.7)),np.float32)[...,None]/255
        out = out*(1-alpha) + fly*alpha
    return np.clip(out,0,255)
