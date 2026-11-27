"""Shot 1 (f0-49): Jerry hangs one-handed from the torn girder, the microphone stand across his
back, Elaine flat over the walkway's edge above him. He tugs his lapel straight, chin up, gives
her a one-armed shrug, and his fingers open: he drops down the picture still mid-shrug while she
lunges after him (common.girder_scene).

The photographed tank and broken walkway surround the fitted beam that Jerry actually grips."""
from common import fire_light, girder_scene

CUT = {
    "shot": 1, "frames": [0, 49],
    "note": "Jerry hangs from the girder, tugs his lapel, shrugs at Elaine and lets go; Elaine lunges after him",
    "plate": {"fn": "backs:hang"},
}


def build(c):
    girder_scene(c)
    fire_light(c, az=70, el=30, strength=3.2)
