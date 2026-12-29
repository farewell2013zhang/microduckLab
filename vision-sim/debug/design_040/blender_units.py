"""Light units: a white diffuse plane (roughness 1, no specular) lit by (a) a sun of strength 1 head-on, (b) a point
light of power 1000 W at 2 m, (c) a world background of 1; the rendered value (Standard view, no exposure)."""
import bpy, numpy as np
def scene(kind):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.render.engine = "BLENDER_EEVEE"; sc.render.resolution_x = sc.render.resolution_y = 64
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"; sc.eevee.taa_render_samples = 4
    m = bpy.data.materials.new("w"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (1, 1, 1, 1); b.inputs["Roughness"].default_value = 1.0
    for k in ("Specular IOR Level", "Specular"):
        if k in b.inputs: b.inputs[k].default_value = 0.0
    bpy.ops.mesh.primitive_plane_add(size=4); bpy.context.object.data.materials.append(m)
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    if kind == "sun":
        bpy.ops.object.light_add(type="SUN", location=(0, 0, 3)); bpy.context.object.data.energy = 1.0
    elif kind == "point":
        bpy.ops.object.light_add(type="POINT", location=(0, 0, 2)); bpy.context.object.data.energy = 1000.0; bpy.context.object.data.shadow_soft_size = 0
    else:
        w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    bpy.ops.object.camera_add(location=(0, 0, 1.0)); sc.camera = bpy.context.object
    sc.render.filepath = "/tmp/_u.png"
    bpy.ops.render.render(write_still=False)
    sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.filepath = f"/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/_u_{kind}.exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath); px = np.array(img.pixels[:]).reshape(64, 64, 4)
    print(kind, "value", round(float(px[24:40, 24:40, 0].mean()), 4), flush=True)
for k in ("sun", "point", "world"):
    scene(k)
