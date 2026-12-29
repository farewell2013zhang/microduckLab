"""EEVEE speed check on this machine (2026-11-16): a textured floor, boxes, a sun and a spot light; 720 x 1280."""
import time, sys
import bpy
import numpy as np

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = 720, 1280
sc.render.image_settings.file_format = "PNG"
try:
    sc.eevee.taa_render_samples = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 16
except Exception as e:
    print("samples", e)
tex = "/Users/samsung-pc/MicroduckLab/vision-sim/data/textures_proc/wood.png"


def mat(name, img=None, rgb=(0.5, 0.5, 0.5), scale=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    if img:
        t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(img)
        mp = m.node_tree.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (scale, scale, 1)
        tc = m.node_tree.nodes.new("ShaderNodeTexCoord")
        m.node_tree.links.new(tc.outputs["Generated" if scale == 1 else "Object"], mp.inputs["Vector"])
        m.node_tree.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        m.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = 0.6
    return m


bpy.ops.mesh.primitive_plane_add(size=20); bpy.context.object.data.materials.append(mat("floor", tex, scale=0.6))
for i, (x, y, s, c) in enumerate([(1.4, -0.2, 0.1, (0.6, 0.4, 0.2)), (1.6, 0.3, 0.15, (0.2, 0.3, 0.7)), (1.1, 0.0, 0.05, (0.8, 0.1, 0.1))]):
    bpy.ops.mesh.primitive_cube_add(size=2 * s, location=(x, y, s)); bpy.context.object.data.materials.append(mat(f"b{i}", rgb=c))
bpy.ops.mesh.primitive_plane_add(size=6, location=(3.0, 0, 1), rotation=(0, np.pi / 2, 0)); bpy.context.object.data.materials.append(mat("wall", rgb=(0.8, 0.78, 0.72)))
bpy.ops.object.light_add(type="SUN", location=(1, -2.5, 1.4)); bpy.context.object.data.energy = 3; bpy.context.object.rotation_euler = (1.1, 0, -0.2)
bpy.ops.object.light_add(type="SPOT", location=(1.4, 0.4, 2.2)); bpy.context.object.data.energy = 300
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.3, 0.32, 0.35, 1)
bpy.ops.object.camera_add(location=(0, 0, 0.25), rotation=(np.radians(88), 0, np.radians(-90)))
sc.camera = bpy.context.object; sc.camera.data.lens_unit = "FOV"; sc.camera.data.angle = np.radians(60)
for k in range(4):
    t0 = time.time(); sc.render.filepath = f"/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/blender_test_{k}.png"
    bpy.ops.render.render(write_still=True)
    print(f"render {k}: {time.time() - t0:.2f}s", flush=True)
    sc.camera.rotation_euler[2] += 0.05
