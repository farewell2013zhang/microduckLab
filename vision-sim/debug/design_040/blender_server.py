"""Blender (EEVEE) render server for the vision sim (2026-11-16). Runs in its own venv (~/MicroduckLab/.venvs/blender:
bpy needs numpy 1.26). Protocol on stdin/stdout, one JSON per line:
  first line: the scene {"geoms": [...], "lights": [...], "ambient": [r,g,b], "camera": {...}, "out": path}
  then per frame: {"cam": 4x4 row-major, "geoms": {id: [pos(3), mat(9), size(3)]}, "lights": [scale per light],
                   "head": [r,g,b] (headlight colour), "exposure": float}  -> renders to out, prints "done"
Units (blender_units.py, white diffuse plane): sun strength s -> s/pi; point power P at d -> P/(4 pi^2 d^2);
world colour c -> c. MuJoCo colours and light colours are display values: colours are taken to linear (sRGB),
lights are scaled so that a MuJoCo light of diffuse e gives a lit white plane e (at the reference distance)."""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix


def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def material(spec, cache={}):
    key = json.dumps(spec, sort_keys=True)
    if key in cache:
        return cache[key]
    m = bpy.data.materials.new(f"m{len(cache)}")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    rgba = spec.get("rgba", [0.5, 0.5, 0.5, 1])
    if spec.get("file"):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(spec["file"], check_existing=True)
        t.projection = "BOX"
        t.projection_blend = 0.15
        mp = nt.nodes.new("ShaderNodeMapping")
        r = spec.get("repeat", [1, 1])
        mp.inputs["Scale"].default_value = (r[0], r[1], r[0])  # repeats per metre (MuJoCo texuniform)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        if rgba[:3] != [1, 1, 1] and rgba[:3] != [0.5, 0.5, 0.5]:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            nt.links.new(t.outputs["Color"], mix.inputs[6])
            mix.inputs[7].default_value = (*srgb_to_lin(rgba[:3]), 1)
            nt.links.new(mix.outputs[2], b.inputs["Base Color"])
        else:
            nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*srgb_to_lin(rgba[:3]), 1)
    refl = float(spec.get("reflectance", 0.0))
    b.inputs["Roughness"].default_value = 0.65 - 2.5 * refl if refl > 0 else 0.7
    for k in ("Specular IOR Level",):
        if k in b.inputs:
            b.inputs[k].default_value = 0.3 + 2.0 * refl
    cache[key] = m
    return m


def add_geom(g):
    t, s = g["type"], g["size"]
    if t == "plane":
        bpy.ops.mesh.primitive_plane_add(size=2.0)
        o = bpy.context.object
        o.scale = (s[0] or 30.0, s[1] or 30.0, 1.0)
        bpy.ops.object.transform_apply(scale=True)  # texture coordinates in metres
    elif t == "box":
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        o = bpy.context.object
    elif t in ("sphere", "ellipsoid"):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=48, ring_count=24)
        o = bpy.context.object
        bpy.ops.object.shade_smooth()
    elif t == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=2.0, vertices=48)
        o = bpy.context.object
        bpy.ops.object.shade_smooth()
    elif t == "capsule":
        bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=2.0, vertices=48)
        o = bpy.context.object
        bpy.ops.object.shade_smooth()
        # end caps: two spheres joined (scaled with the radius only)
        caps = []
        for z in (-1, 1):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=48, ring_count=24, location=(0, 0, z))
            bpy.ops.object.shade_smooth()
            caps.append(bpy.context.object)
        for c in caps:
            c.select_set(True)
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.join()
        o = bpy.context.object
    else:
        return None
    o.name = f"g{g['id']}"
    o.data.materials.append(material(g["material"]))
    o["kind"] = t
    place(o, g["pos"], g["mat"], s)
    return o


def place(o, pos, mat, size):
    R = np.asarray(mat, float).reshape(3, 3)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = pos
    o.matrix_world = Matrix(M.tolist())
    t = o["kind"]
    if t == "box":
        o.scale = (size[0], size[1], size[2])
    elif t == "sphere":
        o.scale = (size[0],) * 3
    elif t == "ellipsoid":
        o.scale = (size[0], size[1], size[2])
    elif t == "cylinder":
        o.scale = (size[0], size[0], size[1])
    elif t == "capsule":
        o.scale = (size[0], size[0], size[1])  # caps squashed into ellipsoids at the ends (approximation)


def look_along(o, d):
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    # Blender lights shine along their local -Z
    z = -d
    x = np.cross([0, 0, 1], z) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z
    M[:3, 3] = o.location
    o.matrix_world = Matrix(M.tolist())


def main():
    sc_in = json.loads(sys.stdin.readline())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    cam = sc_in["camera"]
    sc.render.resolution_x, sc.render.resolution_y = cam["width"], cam["height"]
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 0
    sc.render.filepath = sc_in["out"]
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.eevee.taa_render_samples = int(sc_in.get("samples", 16))
    if hasattr(sc.eevee, "use_raytracing"):
        sc.eevee.use_raytracing = True
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (*srgb_to_lin(sc_in["ambient"]), 1)
    objs = {}
    for g in sc_in["geoms"]:
        o = add_geom(g)
        if o is not None:
            objs[g["id"]] = o
    lights = []
    for L in sc_in["lights"]:
        e = srgb_to_lin(L["diffuse"])
        if L["directional"]:
            bpy.ops.object.light_add(type="SUN", location=L["pos"])
            o = bpy.context.object
            o.data.energy = 1.0
            o.data.color = tuple(e / max(e.max(), 1e-6))
            base = math.pi * float(e.max())
            o.data.angle = math.radians(2.0 + 10.0 * L.get("softness", 0.0))
        else:
            bpy.ops.object.light_add(type="SPOT" if L["spot"] else "POINT", location=L["pos"])
            o = bpy.context.object
            o.data.color = tuple(e / max(e.max(), 1e-6))
            base = 4 * math.pi ** 2 * L["ref_dist"] ** 2 * float(e.max())
            if L["spot"]:
                o.data.spot_size = math.radians(2 * L["cutoff"])
                o.data.spot_blend = min(1.0, 0.15 + 0.1 * L.get("exponent", 1.0))
            o.data.shadow_soft_size = 0.05 + 0.3 * L.get("softness", 0.0)
        o.data.use_shadow = bool(L["castshadow"])
        o.data.energy = base
        look_along(o, L["dir"])
        lights.append((o, base))
    # the headlight: a point light at the camera
    bpy.ops.object.light_add(type="POINT", location=(0, 0, 0))
    head = bpy.context.object
    head.data.use_shadow = False
    head_ref = sc_in["head_ref_dist"]
    bpy.ops.object.camera_add()
    c = bpy.context.object
    sc.camera = c
    c.data.sensor_fit = "VERTICAL"
    c.data.angle_y = math.radians(cam["fovy"])
    c.data.clip_start, c.data.clip_end = 0.01, 50.0
    print("ready", flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        if msg.get("quit"):
            break
        M = np.asarray(msg["cam"], float).reshape(4, 4)
        c.matrix_world = Matrix(M.tolist())
        head.location = M[:3, 3]
        hd = srgb_to_lin(msg["head"])
        head.data.color = tuple(hd / max(hd.max(), 1e-6))
        head.data.energy = 4 * math.pi ** 2 * head_ref ** 2 * float(hd.max())
        for gid, (pos, mat, size) in msg["geoms"].items():
            o = objs.get(int(gid))
            if o is not None:
                place(o, pos, mat, size)
        for (o, base), k in zip(lights, msg["lights"]):
            o.data.energy = base * k
        sc.view_settings.exposure = float(msg.get("exposure", 0.0))
        if msg.get("debug"):
            import sys as _s
            print("cam", [round(x, 3) for x in c.matrix_world.translation], [round(x, 3) for x in c.matrix_world.to_euler()], file=_s.stderr)
            for o in bpy.data.objects:
                print(o.name, o.type, [round(x, 2) for x in o.matrix_world.translation], [round(x, 2) for x in o.dimensions], file=_s.stderr)
            bpy.ops.wm.save_as_mainfile(filepath=msg["debug"])
        bpy.ops.render.render(write_still=True)
        print("done", flush=True)


if __name__ == "__main__":
    main()
