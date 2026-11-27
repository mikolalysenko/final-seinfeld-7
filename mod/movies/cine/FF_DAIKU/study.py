"""Support on the weather deck between the two views of the crater."""


def build(c):
    import math
    import bpy
    from mathutils import Matrix
    import deck_world, deck_action, collapse

    before = set(bpy.data.objects)
    deck_world.build(c, photographed=True)
    # The reverse shot looks along the planks, with the near rail behind the
    # falling pair. The flash close-ups and final profile use the native deck.
    turn = Matrix.Translation((.86,0,0)) @ Matrix.Rotation(math.radians(96),4,"Z")
    for obj in set(bpy.data.objects)-before:
        if obj.type != "MESH":
            continue
        if obj.name.startswith(("continuous rail","railing upright")):
            mid_y = sum(v.co.y for v in obj.data.vertices)/len(obj.data.vertices)
            if mid_y > 1:
                obj.hide_render = True
                continue
        obj.matrix_world = turn @ obj.matrix_world
        for f,hidden in [(661,True),(723,False),(770,True)]:
            obj.hide_render=hidden
            obj.keyframe_insert("hide_render",frame=f)
    elaine, george = deck_action.build(c)
    # The reverse camera sees the couple from Elaine's other side. Reflect the
    # pair about her centreline together so the fitted shoulder grip, planted
    # feet and facial poses all carry through to the reverse view.
    pair = bpy.data.objects.new("reverse angle blocking",None)
    c.scene.collection.objects.link(pair)
    for actor in (elaine,george):
        actor.arm.parent = pair
    for f,x,scale in [(661,0,1),(722,0,1),(723,.7,-1)]:
        pair.location.x=x
        pair.scale.x=scale
        pair.keyframe_insert("location",frame=f)
        pair.keyframe_insert("scale",frame=f)
    # Hold George outside the frame until his first step into the reverse.
    entrance = bpy.data.objects.new("approach from the starboard rail",None)
    c.scene.collection.objects.link(entrance)
    entrance.parent=pair
    george.arm.parent=entrance
    for f,x in [(661,50),(722,50),(723,0)]:
        entrance.location.x=x
        entrance.keyframe_insert("location",frame=f)
    # Advance his look to the flare. The held grip is identical on both sides
    # of the hold and his rising pose remains the original solved rig motion.
    from gang import at_keys
    state=george.state
    george.state=lambda f: state(round(at_keys(
        [(661,661),(752,752),(758,776),(765,780),(796,796)],f,smooth=False)))
    collapse.camera(c,elaine,george)
