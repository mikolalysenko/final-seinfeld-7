"""Jerry, Elaine and the empty wheelchair sink into the swirling Lifestream."""

CUT = {'shot': 4, 'frames': [225, 300], 'note': 'Elaine, Jerry, the empty chair and wooden boards sink into the glowing Lifestream', 'plate': {'ff7':True,'clean':True}, 'samples': 48, 'bloom': 0.08}


def build(c):
    from common import sink_scene
    sink_scene(c)
