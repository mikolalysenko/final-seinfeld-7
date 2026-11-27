"""Build the Monk's booth coda from the assembled ending and the project's diner art.

Render and assemble ENDING2E with Cine, then run this script in the checkout.
The ending engine starts the staff roll at frame 7896 independently of STR length.
"""

import json
import math
import subprocess

from PIL import Image, ImageDraw, ImageFont

from fs7 import config
from fs7.cine.cuts import find

ROOT = config.MOD
MOVIE = config.WORK / "movies" / "ENDING2E"
DINER = 7520
END = 7890
COUNT = 7981


def muffin_bottom(draw, x, y, size):
    """A torn blueberry muffin in its pleated liner, seen at diner-camera scale."""
    def pt(u, v):
        return (round(x + u * size), round(y + v * size))
    draw.polygon([pt(-1, -.1), pt(1, -.1), pt(.69, .78), pt(-.66, .78)],
                 fill="#e5bc80", outline="#69432e")
    for u in (-.62, -.18, .28, .65):
        draw.line([pt(u, .13), pt(u * .72, .69)], fill="#98633d")
    draw.polygon([pt(-1, -.1), pt(-.77, -.47), pt(-.39, -.33), pt(-.13, -.55),
                  pt(.18, -.36), pt(.59, -.48), pt(.94, -.24), pt(.98, -.04),
                  pt(.5, .16), pt(-.37, .2)], fill="#e4a04f", outline="#97592c")
    for u, v in ((-.46, -.12), (.38, -.14)):
        draw.ellipse([pt(u-.12, v-.11), pt(u+.12, v+.08)], fill="#4c3546")


def booth(frame, sign):
    # Compose in display pixels before expanding to the STR's double-width pixels.
    img = Image.new("RGB", (320, 192), "#253d3c")
    p = ImageDraw.Draw(img)
    p.rectangle((0, 16, 319, 83), fill="#b7c4b3")
    for x in range(-45, 320, 48):
        p.line((x, 17, x + 36, 82), fill="#aabab2", width=2)
    p.rectangle((35, 20, 135, 65), fill="#617b70")
    img.paste(sign, (37, 21))
    p.rectangle((0, 73, 319, 79), fill="#d3bc83")
    p.rounded_rectangle((-24, 84, 344, 127), 12, fill="#512e30")
    p.rounded_rectangle((-23, 86, 344, 122), 10, fill="#963e3e")
    for x in range(7, 320, 16):
        p.line((x, 87, x, 117), fill="#652a2d", width=2)
        p.line((x + 2, 88, x + 2, 117), fill="#b05049")
    p.polygon([(0, 117), (320, 110), (320, 151), (0, 151)], fill="#e3c591")
    p.ellipse((23, 129, 78, 139), fill="#ab8a60")
    p.ellipse((23, 127, 77, 136), fill="#eee2bd")
    p.ellipse((59, 109, 72, 124), outline="#f2dfb7", width=3)
    p.rounded_rectangle((33, 108, 63, 131), 5, fill="#eedfc0")
    p.ellipse((33, 105, 63, 113), fill="#f8e9ca")
    p.ellipse((36, 107, 60, 111), fill="#3c2a25")
    # The parcel slides across the table, comes back on refusal, then opens.
    t = frame - DINER
    x = round(112 + 165 * max(0, 1 - t / 20))
    if 100 < t < 202:
        x += round(min(17, (t - 100) * 1.5, (202 - t) * 1.5))
    p.polygon(
        [(x, 97), (x + 76, 99), (x + 76, 137), (x, 134)],
        fill="#b58152",
        outline="#6a4935",
    )
    p.polygon(
        [(x + 76, 99), (x + 92, 90), (x + 92, 127), (x + 76, 137)],
        fill="#825e43",
        outline="#624933",
    )
    p.polygon(
        [(x, 97), (x + 16, 88), (x + 92, 90), (x + 76, 99)],
        fill="#daaf75",
        outline="#745437",
    )
    p.polygon(
        [(x + 33, 98), (x + 43, 98), (x + 43, 135), (x + 33, 135)], fill="#cea76e"
    )
    p.rectangle((x + 5, 102, x + 31, 125), fill="#f2dfb2")
    p.line((x + 9, 107, x + 26, 108), fill="#544839")
    p.line((x + 9, 111, x + 21, 112), fill="#544839")
    p.rectangle((x + 50, 104, x + 72, 119), outline="#863c32", width=2)
    p.text((x + 52, 105), "DUE", fill="#863c32", font=ImageFont.load_default(size=9))
    if t >= 148:
        # Nineteen quarters. Kramer has been carrying the exact postage all week.
        for i in range(min(19, (t - 148) // 2 + 1)):
            cx, cy = 218 + 11 * (i % 4), 121 + (i % 3) * 2 - (i // 4) * 2
            p.ellipse((cx, cy, cx + 12, cy + 4), fill="#7e8175", outline="#5a625c")
            p.line((cx + 2, cy + 1, cx + 9, cy + 1), fill="#e6deb9")
    if t >= 202:
        p.polygon(
            [(x, 97), (x - 14, 86), (x + 1, 79), (x + 18, 89)],
            fill="#dcb276",
            outline="#795b40",
        )
        p.polygon(
            [(x + 68, 91), (x + 82, 77), (x + 100, 80), (x + 92, 91)],
            fill="#ce9e67",
            outline="#795b40",
        )
        p.polygon(
            [(x + 4, 96), (x + 20, 88), (x + 87, 90), (x + 74, 99)], fill="#4c342a"
        )
        # First a single recognizable bottom; then the absurd quantity shoulders it aside.
        for dx, dy, radius, delay in ((54, 83, 14, 0), (34, 77, 13, 6), (68, 75, 12, 10),
                                     (18, 85, 12, 13), (45, 89, 15, 16), (64, 89, 12, 20)):
            rise = min(1.0, max(0, (t - 202 - delay) / 6))
            if rise:
                muffin_bottom(p, x+dx, round(96+(dy-96)*rise), radius)
        # The last one lands squarely in Jerry's coffee. Hold the mess through the final line.
        if t >= 254:
            flight = min(1.0, (t-254)/17)
            cx = round(x+20+(48-x-20)*flight)
            cy = round(79+29*flight-36*math.sin(math.pi*flight))
            muffin_bottom(p, cx, cy, 12)
            splash = t-271
            if 0 <= splash < 10:
                for direction in (-1, 1):
                    px = 48 + direction*(10+splash)
                    py = 108 - round(11*math.sin(math.pi*splash/10))
                    p.ellipse((px, py, px+2, py+2), fill="#563523")
    p.rectangle((0, 152, 319, 191), fill="black")
    return img.resize((640, 192), Image.Resampling.NEAREST)


def main():
    src = MOVIE / "ENDING2E-cine.mp4"
    assembly = json.loads((MOVIE / "cine" / "assemble.json").read_text())
    expected = {cut.name for cut in find("ENDING2E")}
    if (
        set(assembly["cuts"]) != expected
        or assembly["missing"]
        or assembly["frames"] != COUNT
    ):
        raise ValueError("Assemble every finale cut before adding the booth coda")
    encoded = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate",
            "-of",
            "json",
            str(src),
        ]
    )
    stream = json.loads(encoded)["streams"][0]
    if (
        stream["width"],
        stream["height"],
        int(stream["nb_frames"]),
        stream["r_frame_rate"],
    ) != (640, 192, COUNT, "15/1"):
        raise ValueError(f"Unexpected finale picture format: {stream}")
    target = MOVIE / "ENDING2E-postage-muffins.mp4"
    tmp = target.with_suffix(".part.mp4")
    with Image.open(ROOT / "graphics/concept/CA-04-monks.png") as logo:
        sign = (
            logo.crop((0, 0, logo.width, int(logo.height * 0.68)))
            .resize((96, 42), Image.Resampling.LANCZOS)
            .convert("RGB")
        )
    # Shorten the sustained rescue shot. The full closing face montage and Susan's
    # fade still play before the booth. The original score and all frame addresses stay put.
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(src),
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "640x192",
        "-framerate",
        "15",
        "-i",
        "pipe:0",
        "-filter_complex",
        "[0:v]split[a][b];[a]trim=end_frame=7402,setpts=PTS-STARTPTS[a1];"
        "[b]trim=start_frame=7671:end_frame=7789,setpts=PTS-STARTPTS[b1];"
        "[a1][b1][1:v]concat=n=3:v=1:a=0[out]",
        "-map",
        "[out]",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for f in range(DINER, COUNT):
            pic = booth(f, sign) if f < END else Image.new("RGB", (640, 192))
            proc.stdin.write(pic.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg could not assemble the ending")
    tmp.replace(target)


if __name__ == "__main__":
    main()
