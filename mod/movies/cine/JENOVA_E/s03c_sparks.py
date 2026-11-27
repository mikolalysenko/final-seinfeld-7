"""His sleeve clears the sparking coupler."""

CUT = {
    "shot": 3, "frames": [315, 330],
    "note": "His sleeve clears the sparking coupler",
    "plate": {"fn": "doorway:spark"},
}


def build(c):
    import handling

    handling.pull(c)
