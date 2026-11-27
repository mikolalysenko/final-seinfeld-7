"""What JENOVA_E's cuts share: Newman, the chamber's light, and FF7's camera on the tank.

The chamber's floor is z = 0. In shots 1-3 and 8 Newman stands at the origin facing -y; the door
with FF7's chrome figure is in front of him (-y) and the tank behind it. Shot 9 is its own
world: Babs's eyes are the origin, she faces -y, and the camera rides FF7's push-in (`tank`).
"""
import acting
import gang
from acting import frame_head, frame_point  # noqa: F401  (the cuts import them from here)

# the five lines (mod/movies/JENOVA_E.toml [subtitles]): first frame, characters; typed on at 17 a second
LINES = {1: (0, 9), 2: (57, 27), 3: (111, 35), 4: (180, 31), 5: (226, 14)}


def newman(c):
    """Newman and his one head for the whole movie (`calm`), with the face that acts on it."""
    actor = gang.cast(c, "newman", head="calm")
    return actor, acting.Face(c, actor, "newman")


def speak(face, *lines):
    for n in lines:
        first, chars = LINES[n]
        face.say(first, chars, seed=n)


def chamber_light(c, up=1.0, rim=1.0, fill=0.05, tank=0.0, front=0.0):
    """The sealed chamber: dark, the light coming up from the floor grating in front of him
    (`up`), a cold edge from the lamps behind (`rim`), the tank's blue from in front once the
    door is open (`tank`). Returns the up-light, so a cut can bring it up."""
    key = c.sun(az=8, el=-38, strength=2.3 * up, color=(0.80, 0.90, 0.86), angle=25)
    if rim:
        c.sun(az=165, el=35, strength=0.9 * rim, color=(0.50, 0.72, 0.80), angle=15)
    if front:
        c.sun(az=-20, el=20, strength=front, color=(0.85, 0.9, 0.95), angle=30)
    if tank:
        c.sun(az=0, el=8, strength=tank, color=(0.42, 0.62, 1.0), angle=30)
    c.ambient(fill, (0.6, 0.8, 0.9))
    return key
