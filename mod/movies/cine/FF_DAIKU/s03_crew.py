"""Peterman keeps reading while his wheeled tiger rolls during the jolt."""

CUT = {
    "shot": 3,
    "frames": [391, 440],
    "engine": "eevee",
    "samples": 32,
    "plate": {"fn": "weather_deck:overhead"},
    "note": "Peterman keeps reading while his wheeled tiger rolls during the jolt",
}


def build(c):
    import crew, deck_world, weather_deck

    deck_world.build(c, photographed=True)

    crew.build(c)
    weather_deck.low_camera(c)
