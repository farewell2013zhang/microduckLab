"""Indoor test worlds closer to real rooms (user, 2026-11-16; seeds >= 310, never tuned on).

Procedural textures (numpy, no downloads): wooden planks, carpet, tiles with grout, painted wall, cardboard, book
spines, fabric; a patterned target. Rooms: a wall with a skirting board, furniture with legs, piles of boxes and
books; a window light from the side and a warm ceiling light; some worlds drift the light slowly (clouds / auto
exposure). The target's path is laid so that it passes in front of, or right next to, still things of a similar
colour or texture (does a moving region pull in a still thing behind it?).

The target stays one geom (the truth renders of debug/design_029/record_runs.py are per geom).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mujoco
import numpy as np

import heldout as H
import track_sim as T

FLOOR_REP = float(__import__('os').environ.get('RW_FLOOR_REP', '8.0'))  # (checking the floor scale)
TEX = Path(__file__).resolve().parent / "data" / "textures_proc"


# ---------------------------------------------------------------- textures
def _noise(rng, h, w, scale, octaves=4):
    """Smooth value noise in [0, 1]: random grids blown up and summed over octaves."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, int(h / scale * 2 ** o)), max(2, int(w / scale * 2 ** o))
        g = rng.random((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    out /= tot
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


def _save(name, img):
    TEX.mkdir(parents=True, exist_ok=True)
    p = TEX / f"{name}.png"
    cv2.imwrite(str(p), cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    return str(p)


def wood_planks(rng, size=1024, planks=6, base=(150, 100, 60)):
    """Planks running along x: each its own tone, a stretched grain, knots, dark seams between planks and at
    staggered plank ends."""
    h = w = size
    img = np.zeros((h, w, 3), np.float32)
    pw = h // planks
    for i in range(planks):
        tone = np.array(base) * rng.uniform(0.75, 1.2) + rng.normal(0, 6, 3)
        grain = _noise(rng, pw, w * 4, 40, 3)
        grain = cv2.resize(grain, (w, pw))  # stretched along the plank
        rings = 0.5 + 0.5 * np.sin(grain * 40 + _noise(rng, pw, w, 200, 2) * 6)
        shade = 0.82 + 0.12 * rings + 0.08 * _noise(rng, pw, w, 30, 3)
        img[i * pw:(i + 1) * pw] = tone[None, None] * shade[..., None]
        for _ in range(rng.integers(0, 3)):  # knots
            cx, cy = rng.integers(0, w), i * pw + rng.integers(pw // 4, 3 * pw // 4)
            cv2.ellipse(img, (int(cx), int(cy)), (int(rng.integers(8, 18)), int(rng.integers(4, 8))), 0, 0, 360, tuple(float(c) * 0.55 for c in tone), -1)
        img[i * pw:i * pw + 3] *= 0.45  # seam
        x_end = int(rng.integers(0, w))
        img[i * pw:(i + 1) * pw, x_end:x_end + 3] *= 0.5  # plank end
    return cv2.GaussianBlur(img, (3, 3), 0)


def carpet(rng, size=1024, base=(110, 40, 45), border=(40, 30, 70)):
    """Fibre noise over a mottled ground, with a rug border band."""
    h = w = size
    mot = 0.85 + 0.25 * _noise(rng, h, w, 180, 3)
    fib = 0.85 + 0.3 * rng.random((h, w)).astype(np.float32)
    img = np.array(base, np.float32)[None, None] * (mot * fib)[..., None]
    b = size // 12
    for k in range(3 if border is not None else 0):
        m = np.zeros((h, w), bool)
        m[b * (1 + k):b * (1 + k) + b // 3, b:-b] = True
        m[-(b * (1 + k) + b // 3):-(b * (1 + k)), b:-b] = True
        img[m] = np.array(border, np.float32) * fib[m][:, None]
    return cv2.GaussianBlur(img, (3, 3), 0)


def tiles(rng, size=1024, n=4, base=(205, 200, 190), grout=(120, 115, 105)):
    """Square tiles with grout lines, a slight tone per tile, speckles."""
    h = w = size
    img = np.zeros((h, w, 3), np.float32)
    s = size // n
    for i in range(n):
        for j in range(n):
            tone = np.array(base, np.float32) * rng.uniform(0.92, 1.05)
            sp = 0.94 + 0.06 * _noise(rng, s, s, 20, 3) + 0.04 * (rng.random((s, s)) > 0.995)
            img[i * s:(i + 1) * s, j * s:(j + 1) * s] = tone[None, None] * sp[..., None]
    g = max(4, size // 128)
    for k in range(n + 1):
        img[max(k * s - g // 2, 0):k * s + g // 2] = grout
        img[:, max(k * s - g // 2, 0):k * s + g // 2] = grout
    return cv2.GaussianBlur(img, (3, 3), 0)


def plaster(rng, size=512, base=(225, 220, 205)):
    return np.array(base, np.float32)[None, None] * (0.93 + 0.07 * _noise(rng, size, size, 60, 4))[..., None]


def cardboard(rng, size=512, base=(175, 135, 90)):
    """Corrugated brown with a tape strip and a printed mark."""
    img = np.array(base, np.float32)[None, None] * (0.9 + 0.1 * _noise(rng, size, size, 50, 3))[..., None]
    img *= (0.97 + 0.03 * np.sin(np.arange(size) / 3.0))[None, :, None]
    t0 = size // 2 - size // 14
    img[:, t0:t0 + size // 7] = np.array([200, 185, 150], np.float32) * (0.95 + 0.05 * _noise(rng, size, size // 7, 30, 2))[..., None]
    cv2.putText(img, "FRAGILE", (size // 10, size // 4), cv2.FONT_HERSHEY_SIMPLEX, size / 400, (120, 40, 30), max(1, size // 200))
    return img


def books(rng, size=512):
    """Rows of book spines of many colours."""
    img = np.zeros((size, size, 3), np.float32)
    x = 0
    while x < size:
        wdt = int(rng.integers(size // 30, size // 10))
        col = rng.uniform(40, 220, 3)
        img[:, x:x + wdt] = col
        img[size // 6:size // 6 + 4, x:x + wdt] = col * 0.5
        img[-size // 6:-size // 6 + 4, x:x + wdt] = col * 0.5
        img[:, x:x + 2] *= 0.4
        x += wdt
    return img * (0.92 + 0.08 * _noise(rng, size, size, 40, 2))[..., None]


def fabric(rng, size=512, base=(70, 90, 120)):
    """A woven fabric: a fine cross weave over a soft mottle."""
    yy, xx = np.mgrid[0:size, 0:size]
    weave = 0.9 + 0.05 * np.sin(xx * 1.6) * np.sin(yy * 1.6) + 0.05 * _noise(rng, size, size, 100, 3)
    return np.array(base, np.float32)[None, None] * weave[..., None]


def patterned_ball(rng, size=512, a=(220, 40, 30), b=(245, 240, 230)):
    """Two colours in patches (a toy ball): a curved stripe pattern that shows the ball turning."""
    yy, xx = np.mgrid[0:size, 0:size] / size
    m = (np.sin(2 * np.pi * (3 * xx + 0.6 * np.sin(2 * np.pi * yy))) > 0.2)
    img = np.where(m[..., None], np.array(a, np.float32), np.array(b, np.float32))
    return cv2.GaussianBlur(img, (5, 5), 0)


def make_textures(seed=310):
    rng = np.random.default_rng([seed, 40])
    return {
        "wood": _save("wood", wood_planks(rng)),
        "wood_dark": _save("wood_dark", wood_planks(rng, base=(95, 60, 35))),
        "carpet": _save("carpet", carpet(rng, border=None)),
        "carpet_grey": _save("carpet_grey", carpet(rng, base=(110, 110, 105), border=None)),
        "tiles": _save("tiles", tiles(rng)),
        "plaster": _save("plaster", plaster(rng)),
        "cardboard": _save("cardboard", cardboard(rng)),
        "books": _save("books", books(rng)),
        "fabric": _save("fabric", fabric(rng)),
        "fabric_red": _save("fabric_red", fabric(rng, base=(150, 45, 40))),
        "ball": _save("ball", patterned_ball(rng)),
    }


# ---------------------------------------------------------------- rooms
def _tri(x):
    return (2 / np.pi) * np.arcsin(np.sin(x))


# target paths (on the floor: z = the target's half height), all passing in front of the room's still things
def roll_across(t):
    return np.array([1.2, 0.6 * _tri(0.6 * t + 0.4), 0.04])


def slide_front(t):
    return np.array([1.05, 0.55 * _tri(0.5 * t + 0.7), 0.06])


def walk_across(t):
    return np.array([1.15, 0.6 * _tri(0.45 * t + 1.0), 0.09])


def circle_floor(t):
    a = 0.5 * t
    return np.array([1.15 + 0.3 * np.cos(a), 0.35 * np.sin(a), 0.04])


def weave(t):
    return np.array([1.05 + 0.25 * np.sin(0.9 * t), 0.5 * np.sin(0.6 * t + 0.3), 0.05])


def approach_floor(t):
    return np.array([1.7 - 0.08 * t, 0.2 * np.sin(0.8 * t), 0.06])


T.SCENARIOS.update({"roll_across": roll_across, "slide_front": slide_front, "walk_across": walk_across,
                    "circle_floor": circle_floor, "weave": weave, "approach_floor": approach_floor})


class Room:
    """Spec edits: a textured floor, walls, furniture and lights."""

    def __init__(self, floor, floor_m=1.6, items=(), lights="day"):
        self.floor, self.floor_m, self.items, self.lights = floor, floor_m, items, lights

    def __call__(self, spec):
        tx = make_textures()
        mats = {}

        def mat(name, rep=1.0, refl=0.0):
            if name not in mats:
                t = spec.add_texture(name=f"tex_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=tx[name])
                m = spec.add_material(name=f"mat_{name}", texuniform=True, texrepeat=[rep, rep], reflectance=refl, specular=0.15, shininess=0.3)
                m.textures = ["", f"tex_{name}"] + [""] * 8
                mats[name] = m.name
            return mats[name]

        # the floor: the scene's ground plane takes the image texture; repeats per metre
        texture = next(x for x in spec.textures if x.name == "groundplane")
        texture.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
        texture.file = tx[self.floor]
        material = next(x for x in spec.materials if x.name == "groundplane")
        material.texrepeat = [FLOOR_REP / self.floor_m, FLOOR_REP / self.floor_m]
        material.specular, material.shininess = 0.15, 0.3
        material.texuniform = True
        material.reflectance = {"wood": 0.06, "wood_dark": 0.06, "tiles": 0.12}.get(self.floor, 0.0)
        # walls: behind and to the left, with a skirting board
        wb = spec.worldbody
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[3.0, 0, 1.0], size=[0.02, 3.0, 1.0], material=mat("plaster", 1.0), contype=0, conaffinity=0)
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[1.0, 1.7, 1.0], size=[2.0, 0.02, 1.0], material=mat("plaster", 1.0), contype=0, conaffinity=0)
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[2.97, 0, 0.05], size=[0.02, 3.0, 0.05], rgba=[0.95, 0.95, 0.93, 1], contype=0, conaffinity=0)
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[1.0, 1.67, 0.05], size=[2.0, 0.02, 0.05], rgba=[0.95, 0.95, 0.93, 1], contype=0, conaffinity=0)
        for kind, pos, size, look in self.items:
            g = dict(type=kind, pos=pos, size=size, contype=0, conaffinity=0)
            if isinstance(look, str):
                g["material"] = mat(look, 2.0 if look in ("books", "cardboard") else 1.0)
            else:
                g["rgba"] = look
            wb.add_geom(**g)
        # lights: the scene's own overhead light kept; a window to the side (cool, low) and a warm ceiling lamp
        win = wb.add_light(pos=[1.0, -2.5, 1.4], dir=[0.1, 0.9, -0.45], diffuse=[0.22, 0.25, 0.3], castshadow=True)
        win.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        lamp = wb.add_light(pos=[1.4, 0.4, 2.2], dir=[0, 0, -1], diffuse=[0.2, 0.17, 0.12], castshadow=True, cutoff=70, exponent=2)
        lamp.type = mujoco.mjtLightType.mjLIGHT_SPOT
        for l in (win, lamp):
            l.softness = 0.5
        spec.visual.quality.shadowsize = 4096
        # exposure: the scene's headlight is for the bare test worlds; a room with lamps needs less
        spec.visual.headlight.diffuse = [0.32, 0.32, 0.32]
        spec.visual.headlight.ambient = [0.22, 0.22, 0.22]


def table(x, y, top, leg, look_top, look_leg, w=0.3, d=0.2):
    B, C = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    out = [(B, [x, y, top], [d, w, 0.015], look_top)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            out.append((C, [x + sx * (d - 0.02), y + sy * (w - 0.02), top / 2], [leg, top / 2, 0], look_leg))
    return out


B, C, S = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE
DARK_WOOD_RGBA = [0.3, 0.2, 0.12, 1]
REAL = {
    # a striped red ball rolling past a red sofa and a coffee table's legs
    "room_wood_ball": ("roll_across", Room("wood", items=[(B, [1.95, 0.35, 0.18], [0.35, 0.8, 0.18], "fabric_red"),
                                                         (B, [1.75, 0.2, 0.42], [0.12, 0.3, 0.07], "fabric_red")]
                                                        + table(1.5, -0.25, 0.32, 0.015, "wood_dark", DARK_WOOD_RGBA)),
                       S, "ball", [0.04, 0, 0], None),
    # a cardboard box sliding in front of a pile of the same boxes
    "boxes_tile_cardboard": ("slide_front", Room("tiles", items=[(B, [1.45, -0.2, 0.08], [0.1, 0.12, 0.08], "cardboard"),
                                                               (B, [1.5, 0.1, 0.1], [0.12, 0.14, 0.1], "cardboard"),
                                                               (B, [1.48, -0.05, 0.25], [0.09, 0.1, 0.06], "cardboard"),
                                                               (B, [1.6, 0.4, 0.06], [0.08, 0.1, 0.06], "cardboard")]),
                             B, "cardboard", [0.06, 0.08, 0.06], None),
    # a walker (blue fabric) passing a chair's legs and a bed
    "bedroom_carpet_walker": ("walk_across", Room("carpet", items=[(B, [2.2, 0.0, 0.2], [0.5, 0.9, 0.2], "fabric")]
                                                  + table(1.45, 0.35, 0.3, 0.012, "wood", [0.55, 0.38, 0.22, 1], w=0.15, d=0.15)),
                              B, "fabric", [0.05, 0.09, 0.05], "walk"),
    # a ball circling near a bookshelf, the window light drifting (clouds)
    "hall_wood_window": ("circle_floor", Room("wood", items=[(B, [1.8, -0.3, 0.35], [0.12, 0.45, 0.35], "books"),
                                                           (C, [1.55, 0.5, 0.2], [0.12, 0.2, 0], [0.75, 0.2, 0.15, 1])]),
                         S, "ball", [0.04, 0, 0], "drift"),
    # a small box weaving among a desk's legs, a bin and a pile of books (grey office carpet)
    "office_grey_clutter": ("weave", Room("carpet_grey", items=table(1.6, 0.0, 0.38, 0.015, [0.6, 0.6, 0.62, 1], [0.2, 0.2, 0.22, 1], w=0.45, d=0.25)
                                          + [(C, [1.3, -0.45, 0.12], [0.08, 0.12, 0], [0.25, 0.25, 0.27, 1]),
                                             (B, [1.35, 0.45, 0.06], [0.1, 0.07, 0.06], "books")]),
                            B, "books", [0.05, 0.05, 0.05], None),
    # a white box coming nearer in front of white cabinets, the exposure drifting (auto exposure)
    "kitchen_tile_exposure": ("approach_floor", Room("tiles", items=[(B, [2.1, -0.4, 0.3], [0.25, 0.4, 0.3], [0.9, 0.9, 0.88, 1]),
                                                                   (B, [2.1, 0.45, 0.3], [0.25, 0.4, 0.3], [0.88, 0.88, 0.85, 1])]),
                              B, "plaster", [0.06, 0.06, 0.06], "drift"),
}


def drift(model, t, base={}):
    """Slow light change (clouds over the window, a camera's auto exposure): every light and the headlight scaled
    together, +-15 % over about 15 s."""
    key = id(model)
    if key not in base:
        base[key] = (model.light_diffuse.copy(), model.vis.headlight.diffuse.copy())
    ld, hd = base[key]
    k = 1.0 + 0.15 * np.sin(0.42 * t) + 0.05 * np.sin(1.1 * t + 1.0)
    model.light_diffuse[:] = ld * k
    model.vis.headlight.diffuse[:] = hd * k


def build(world):
    path, room, kind, look, size, change = REAL[world]
    model = T.build_model([0.5, 0.5, 0.5, 1], room)
    geom = H.set_target(model, kind, [1, 1, 1, 1], size)
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"mat_{look}")
    if mid < 0:  # the target's texture not used by the room: added on a rebuild
        def room2(spec, room=room):
            room(spec)
            t = spec.add_texture(name=f"tex_t_{look}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=make_textures()[look])
            m = spec.add_material(name=f"mat_{look}", texuniform=True, texrepeat=[2.0, 2.0])
            m.textures = ["", f"tex_t_{look}"] + [""] * 8
        model = T.build_model([0.5, 0.5, 0.5, 1], room2)
        geom = H.set_target(model, kind, [1, 1, 1, 1], size)
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"mat_{look}")
    model.geom_matid[geom] = mid
    on_frame = drift if change == "drift" else H.walking_shape(geom) if change == "walk" else None
    return model, geom, on_frame


def preview(world, out, t=2.0):
    """One still from the robot's camera at time t (for checking the room)."""
    model, geom, _ = build(world)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    head = T.Head(model, data)
    data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")]] = T.SCENARIOS[REAL[world][0]](t)
    mujoco.mj_forward(model, data)
    img = head.rgb_sharp()
    cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return out


def record(world, seed):
    """As debug/design_029/record_runs.record, for these worlds."""
    import importlib.util
    import json
    spec_ = importlib.util.spec_from_file_location("record_runs", Path(__file__).resolve().parent / "debug/design_029/record_runs.py")
    RR = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(RR)
    model, geom, on_frame = build(world)
    rec = RR.Recorder(model, geom, False)
    if __import__("os").environ.get("RENDER") == "blender":
        # (2026-11-16) the camera picture from Blender (blender_bridge.py); MuJoCo keeps physics and truth renders
        import blender_bridge as BB
        floor_file = make_textures()[REAL[world][1].floor]
        mj_sharp = T.Head.rgb_sharp

        def rgb_sharp(self):
            if getattr(self, "_eye", None) is None:
                first = mj_sharp(self)
                self._eye = BB.BlenderEye(self.m, self.d, self.cam, 2 * T.WIDTH, 2 * T.HEIGHT, floor_file)
                return self._eye.render(self.d, first)
            return self._eye.render(self.d)

        T.Head.rgb_sharp = rgb_sharp
    work = RR.OUT / "_run"
    work.mkdir(parents=True, exist_ok=True)
    T.OUT = work
    result = T.run(REAL[world][0], float(__import__("os").environ.get("SIM_FPS", "15")), seed, False, model, v2=True, on_frame=on_frame, stem=f"{world}_s{seed}", recorder=rec)
    arrays = {k: np.stack(v) for k, v in rec.f.items() if v}
    np.savez_compressed(RR.OUT / f"{world}_s{seed}.npz", K=rec.K, target_geom=geom, **arrays)
    (RR.OUT / f"{world}_s{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rec.rows))
    return result


if __name__ == "__main__":
    import json
    import sys
    if sys.argv[1] == "textures":
        for k, v in make_textures().items():
            print(k, v)
    elif sys.argv[1] == "preview":
        for w in sys.argv[3:] or REAL:
            print(preview(w, f"{sys.argv[2]}/{w}.png"))
    elif sys.argv[1] == "record":
        for a in sys.argv[2:]:
            w, sd = a.split(":")
            r = record(w, int(sd))
            print(json.dumps({"world": w, "seed": int(sd), "locked_pct": r.get("locked_pct"), "well_outlined_pct": r.get("well_outlined_pct"),
                              "not_object_frames": r.get("not_object_frames")}), flush=True)
