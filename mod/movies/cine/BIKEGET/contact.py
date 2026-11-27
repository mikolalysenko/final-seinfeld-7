"""Soft tyre contacts and lamp pools on the photographed road or stair surface."""
import bpy


def pool(c, parent, name, pos, size, opacity, rgb):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)], [], [(0,1,2,3)])
    obj = bpy.data.objects.new(name, mesh)
    c.scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = pos
    obj.scale = (*size, 1)
    material = bpy.data.materials.get(name)
    if not material:
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        material.surface_render_method = "BLENDED"
        nodes, links = material.node_tree.nodes, material.node_tree.links
        nodes.clear()
        coord = nodes.new("ShaderNodeTexCoord")
        distance = nodes.new("ShaderNodeVectorMath")
        distance.operation = "LENGTH"
        links.new(coord.outputs["Object"], distance.inputs[0])
        fade = nodes.new("ShaderNodeMapRange")
        fade.interpolation_type = "SMOOTHERSTEP"
        fade.inputs["To Min"].default_value = opacity
        fade.inputs["To Max"].default_value = 0
        links.new(distance.outputs["Value"], fade.inputs["Value"])
        mix = nodes.new("ShaderNodeMixShader")
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = (*rgb, 1)
        links.new(fade.outputs[0], mix.inputs[0])
        links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
        links.new(emission.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    mesh.materials.append(material)


def ground(c, prop, cart=False, lamp=True):
    parent = prop.obj
    width, front, back = (.84,-.88,1.02) if cart else (.32,-.57,.51)
    pool(c, parent, "chassis shadow", (0,.03,.003), (width*1.28,(back-front)*.78), .50, (.003,.003,.008))
    for x in (-width,width):
        for y in (front,back):
            pool(c,parent,"tyre contact", (x,y,.005), (.15 if cart else .095,.21 if cart else .14), .72,(.002,.002,.005))
    if lamp:
        for x in ((-.59,.59) if cart else (0,)):
            pool(c,parent,"headlight on floor",(x,front-.95,.008),(.48,1.2),.16,(.84,.76,.54))
