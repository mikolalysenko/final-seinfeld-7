"""Shot 5 (f1272-1391): the title. FINAL SEINFELD VII (the title screen's art, T007) stands
over Midgar where FF7's logo does: up out of the flash, held, faded. The city under it is
FF7's own footage from just after its logo has gone (f1392 on), run backwards so it meets
f1392 as the cut ends, and pulled back as FF7's camera pulls back under its logo: no frame
of FF7's logo is left to paint out. From f1392 the frames are FF7's. F1272, the first frame of
FF7's shot, already has the green streak of its logo flying in, so the cut starts there, under
the last of the white flash (T305: it had been one frame of FF7's logo between two white ones)."""
import props

CUT = {
    "shot": 5, "frames": [1272, 1391],
    "note": "the FINAL SEINFELD VII title over Midgar",
    "plate": {"ff7": True, "retime": [[1272, 1472], [1273, 1472], [1391, 1392]],
              "pan": [[1272, 1.8, 16, 10], [1273, 1.8, 16, 10], [1280, 1.67, 18, 13], [1300, 1.37, 21, 18], [1320, 1.17, 8, 7], [1340, 1.08, 2, 3],
                      [1360, 1.04, 1, 2], [1380, 1.01, 0, 1], [1391, 1.0, 0, 0]]},
}


def build(c):
    card = c.prop(props.title_card, name="title", width=0.95)
    card.key(1272, pos=(0, 0, 0.003))
    c.camera.key(1272, pos=(0, -1, 0), target=(0, 0, 0), zoom=320)     # the picture is 1 m wide at the card
    c.opacity(1272, 0.0)
    c.opacity(1273, 0.0)
    c.opacity(1280, 1.0)
    c.opacity(1384, 1.0)
    c.opacity(1391, 0.0, ease="linear")
    c.flash(1272, 0.9)                                                 # the last of FF7's flash, over all of it
    c.flash(1273, 0.8)
    c.flash(1281, 0.0, ease="out")
    c.ambient(0.0)
