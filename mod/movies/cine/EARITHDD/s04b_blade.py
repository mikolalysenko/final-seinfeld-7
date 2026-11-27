"""Shot 4, second part (f279-308): falling with him, the camera climbs the letter opener from
its point past his boots and his coat to his hands on the hilt and his face behind them."""
from common import CARRIED, OPENER, altar_light, cast, grip

CUT = {
    "shot": 4, "frames": [279, 308],
    "note": "up the letter opener to Newman's face as he falls",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "still": 263, "pan": [[279, 1.5, 0, -20], [308, 1.04, 0, 6]], "gain": .52, "blur": 2.4},
}

TOP, SPEED = 9.0, 5.2


def build(c):
    newman = cast(c, "newman", head="smirk")
    opener = c.prop("opener", **OPENER)
    for f in (279, 308):
        newman.place(f, pos=(0, 0.3, TOP - SPEED * (f - 279) / 15), yaw=0, ease="linear")
    newman.pose(279, "descend")
    newman.pose(308, "descend", head=[("x", 22)])
    opener.key(279, on=newman, pos=(0,-.34,1.83), rot=CARRIED["rot"])
    grip(c, newman, 279, opener)
    # Follow the actual grip. Its projected position passes down the frame
    # as the camera climbs the blade; in the final view both hands stay
    # above the lens and his downward gaze is visible between his arms.
    from gang import at_keys
    for f in range(279,309):
        point=opener.point(f,"grip2")
        lift=at_keys([(279,-1.53),(286,-1.22),(294,-.65),(300,-.29),(308,-.15)],f,smooth=False)
        depth=at_keys([(279,1.3),(294,1.0),(308,.86)],f,smooth=False)
        c.camera.key(f,pos=(point.x,point.y-depth,point.z+lift-.23),
                     target=(point.x,point.y,point.z+lift),zoom=305,ease="linear")
    altar_light(c, shaft=0.9, face=(0, 5, 1.2))
