"""Five hundred years later: title."""

CUT = {'shot': 4, 'frames': [978, 1318], 'samples': 16, 'plate': {'fn': 'picture:title_plate', 'over': 'picture:bars'}}

def build(c):
    from OPENINGE.props import title_card
    from picture import title_fade
    card=c.prop(title_card,name="Final Seinfeld VII",width=.95)
    card.key(978,pos=(0,0,.003))
    c.camera.key(978,pos=(0,-1,0),target=(0,0,0),zoom=320)
    c.ambient(0)
    c.opacity(978,1)
    for f in range(1088,1119):c.opacity(f,title_fade(f),ease="linear")
    c.opacity(1318,0)
