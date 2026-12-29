"""Training scenes for the on-board network (design 042; user 2026-11-17: labels from the TRUTH in simulation).

Every seed (>= 1000; the 40 evaluation runs are never used here) makes its own room: floor texture and colour, walls,
3-10 still things (some of the target's colour), lights; one moving target of a random shape / look / path / speed
(some deforming like a walker), in 40 % of scenes a second moving thing; the robot itself stands, walks forward /
back and turns with a gait's bob and sway; its head follows the target (with a tracker's error and lag) or looks
around. Per frame (15 fps, 12 s): the clean picture and the labels at half size (180 x 320), the sensors' camera step.

Labels per pixel (uint8): class in the low 3 bits - 0 sky / nothing, 1 moving solid (the target or the other mover),
2 floor, 3 still thing (furniture, walls), 4 the robot itself; bit 3 (8) moving light: the movers' shadows and
reflections - pixels (not the movers' own) that change by more than Z(alpha) sqrt(2) pixel-noise units when the movers
are taken away.

Sensors: rotation from sensor_model.RobotSensors (head encoders + trunk gyro, its declared errors); translation, floor
normal and height from the truth with errors (the walking trunk's odometry: 10 % of the step + 1 mm, floor tilt 0.5
deg, height 3 mm - all GUESS, to measure on the robot).

Usage: python datagen.py OUT_DIR SEED [SEED ...]     (writes OUT_DIR/s<seed>.npz and a preview png)
"""

from __future__ import annotations

import sys
from pathlib import Path

import colorsys

import cv2
import mujoco
import numpy as np

import motion_evidence as ME
import realistic_worlds as RW
import style_t7t as ST
import track_sim as T
from sensor_model import RobotSensors, declared_cov

FPS = 15.0
HALF = (T.WIDTH // 2, T.HEIGHT // 2)  # cv2 size (w, h) = (180, 320)
S = np.diag([1.0, -1.0, -1.0])
GEOM = mujoco.mjtGeom
KINDS = [GEOM.mjGEOM_SPHERE, GEOM.mjGEOM_BOX, GEOM.mjGEOM_ELLIPSOID, GEOM.mjGEOM_CAPSULE, GEOM.mjGEOM_CYLINDER]
LIGHT_DIFF = ME.Z(ME.ALPHA) * np.sqrt(2.0) * T.PIXEL_NOISE  # a visible change, at alpha, for two noisy pictures
ODO_SCALE_SD, ODO_SD, TILT_SD, HEIGHT_SD = 0.10, 0.001, np.radians(0.5), 0.003  # GUESS


# ------------------------------------------------------------------ random looks
def _rand_rgb(rng, sat=(0.2, 0.9), val=(0.2, 0.95)):
    h, s, v = rng.random(), rng.uniform(*sat), rng.uniform(*val)
    c = cv2.cvtColor(np.uint8([[[h * 179, s * 255, v * 255]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255.0
    return [float(c[0]), float(c[1]), float(c[2])]


def _wood_base(rng):
    """A wood's brown: green and blue as fractions of red (pale birch to dark walnut)."""
    r = rng.uniform(80, 210)
    return (int(r), int(r * rng.uniform(0.55, 0.75)), int(r * rng.uniform(0.3, 0.5)))


def _textures(rng, folder: Path):
    """This scene's own textures (the room code's makers with random colours)."""
    folder.mkdir(parents=True, exist_ok=True)
    c255 = lambda: tuple(int(255 * x) for x in _rand_rgb(rng))
    made = {
        "wood": RW.wood_planks(rng, base=_wood_base(rng)),
        "carpet": RW.carpet(rng, base=c255(), border=None if rng.random() < 0.6 else c255()),
        "tiles": RW.tiles(rng, n=int(rng.integers(3, 7)), base=c255(), grout=c255()),
        "plain": np.clip(np.array(c255(), np.float32)[None, None] + rng.normal(0, 4, (256, 256, 3)), 0, 255),
        "plaster": RW.plaster(rng, base=tuple(int(x) for x in rng.uniform(170, 240, 3))),
        "cardboard": RW.cardboard(rng),
        "books": RW.books(rng),
        "fabric": RW.fabric(rng, base=c255()),
        "ball": RW.patterned_ball(rng, a=c255(), b=c255()),
    }
    files = {}
    for k, img in made.items():
        p = folder / f"{k}.png"
        cv2.imwrite(str(p), cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        files[k] = str(p)
    return files


# ------------------------------------------------------------------ paths
def _path(rng, start_far=True):
    """A floor path: back and forth / circle / waypoints / stop-and-go / approach; 0.05-0.8 m/s."""
    kind = rng.choice(["line", "circle", "waypoints", "stopgo", "approach"])
    speed = float(rng.uniform(0.05, 0.8))
    c = np.array([rng.uniform(0.7, 2.2), rng.uniform(-0.8, 0.8)])
    if kind == "circle":
        r = rng.uniform(0.15, 0.6)
        w = speed / r * rng.choice([-1, 1])
        ph = rng.uniform(0, 2 * np.pi)
        return lambda t: c + r * np.array([np.cos(w * t + ph), np.sin(w * t + ph)])
    if kind == "approach":
        d = rng.normal(0, 1, 2)
        d = np.array([-abs(d[0]) - 0.3, d[1]])
        d /= np.linalg.norm(d)
        c = np.array([rng.uniform(1.8, 2.8), rng.uniform(-0.6, 0.6)])
        # towards the robot and back along d, 1.6 m each way
        return lambda t: c + d * 0.8 * (1 + RW._tri(np.pi / 2 * speed * t / 0.8 - np.pi / 2))
    pts = c + rng.uniform(-0.7, 0.7, (int(rng.integers(2, 6)), 2))
    if kind == "line":
        pts = np.array([pts[0], pts[1], pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    seg = np.maximum(seg, 1e-3)
    cum = np.r_[0, np.cumsum(seg)]
    pauses = rng.uniform(0.5, 2.0, len(pts)) if kind == "stopgo" else np.zeros(len(pts))

    def f(t):
        # time along the polyline with pauses at the corners, going round again
        s, k, tt = 0.0, 0, t
        period = cum[-1] / speed + pauses[: len(seg)].sum()
        tt = tt % period
        for i in range(len(seg)):
            run = seg[i] / speed
            if tt < pauses[i]:
                return pts[i]
            tt -= pauses[i]
            if tt < run:
                return pts[i] + (pts[i + 1] - pts[i]) * tt / run
            tt -= run
        return pts[-1]

    return f


def _mover(rng, files, target_rgb=None):
    kind = KINDS[int(rng.integers(len(KINDS)))]
    a = float(rng.uniform(0.03, 0.09))
    size = {GEOM.mjGEOM_SPHERE: [a, 0, 0], GEOM.mjGEOM_BOX: list(rng.uniform(0.025, 0.09, 3)), GEOM.mjGEOM_ELLIPSOID: list(rng.uniform(0.025, 0.09, 3)),
            GEOM.mjGEOM_CAPSULE: [a * 0.6, float(rng.uniform(0.02, 0.07)), 0], GEOM.mjGEOM_CYLINDER: [a, float(rng.uniform(0.02, 0.08)), 0]}[kind]
    half_h = {GEOM.mjGEOM_SPHERE: size[0], GEOM.mjGEOM_BOX: size[2], GEOM.mjGEOM_ELLIPSOID: size[2], GEOM.mjGEOM_CAPSULE: size[0] + size[1], GEOM.mjGEOM_CYLINDER: size[1]}[kind]
    look = rng.choice(list(files)) if rng.random() < 0.4 else None
    if look in ("wood", "tiles", "plaster", "plain"):
        look = "ball"
    rgba = _rand_rgb(rng) + [1.0] if target_rgb is None else list(target_rgb) + [1.0]
    walker = kind == GEOM.mjGEOM_BOX and rng.random() < 0.35
    return dict(kind=kind, size=[float(x) for x in size], half_h=float(half_h), look=look, rgba=rgba, walker=walker, path=_path(rng),
                lift=float(rng.uniform(0.05, 0.25)) if rng.random() < 0.1 else 0.0)



# ------------------------------------------------------------------ design 055 T7n: the general mix (seeds GEN_FROM..8999)
# (user 2026-12-04: more sim data only if it makes the net more GENERAL) - randomised beyond the old mix, not a copy of
# the twin: flat (untextured) faces of any colour, regular stripes, big and close movers and furniture (the old movers
# were 6-18 cm, the twin's box and real pets / people are far bigger), plain movers as often as textured ones, wider
# lighting, the camera's field of view and frame rate varied, a stronger gait shake. Seeds PHOTO_FROM.. are TEST ONLY:
# real photographic textures from DG_PHOTO (never used in training): 9000-9099 the old geometry, 9100-9199 the general one.
GEN_FROM, PHOTO_FROM = 3000, 9000
T13C_FROM = 6000  # design 055 T13c: 6000-6199 twin failure modes (plain coloured boxes, still targets, legs, shadows, gloss)
T7F_FROM = 4000  # design 055 T7f: 4000-4099 the general mix + colour-blind diversity (camouflage, look-alike clutter, light drift)


def is_gen(seed):
    return GEN_FROM <= seed < PHOTO_FROM or PHOTO_FROM + 100 <= seed < PHOTO_FROM + 200


def stripes(rng, size=512, a=(200, 200, 200), b=(90, 90, 90)):
    """Regular stripes (a rug, a slatted floor, a striped cloth): period 4-40 % of the texture, duty 0.2-0.8, sharp or soft."""
    per = int(size * rng.uniform(0.04, 0.4))
    duty = rng.uniform(0.2, 0.8)
    x = np.arange(size)
    m = ((x % per) < duty * per).astype(np.float32)
    if rng.random() < 0.3:  # a third colour band
        m = m + 0.5 * (((x + per // 3) % per) < 0.15 * per)
    img = np.array(b, np.float32)[None, None] + np.clip(m, 0, 1)[None, :, None] * (np.array(a, np.float32) - np.array(b, np.float32))[None, None]
    img = np.repeat(img, size, 0)
    if rng.random() < 0.5:
        img = img.transpose(1, 0, 2)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.5, 3)))
    return img * (1 + rng.uniform(0, 0.06) * (RW._noise(rng, size, size, 60, 3)[..., None] - 0.5))


def flat(rng, rgb, size=64):
    """A flat face: one colour, at most a faint noise (sd 0-2 levels)."""
    return np.clip(np.array(rgb, np.float32)[None, None] + rng.normal(0, rng.uniform(0, 2), (size, size, 3)), 0, 255)


def mottle(rng, size=512, a=(150, 90, 40), b=(60, 40, 20)):
    """Blotches and streaks (fur, a spotted pet, a printed cloth)."""
    n = RW._noise(rng, size, size, rng.uniform(20, 120), 3)
    if rng.random() < 0.5:
        n = cv2.resize(RW._noise(rng, size, size // 8, 6, 3), (size, size), interpolation=cv2.INTER_CUBIC)
    m = n > rng.uniform(0.35, 0.65) if rng.random() < 0.6 else n
    m = cv2.GaussianBlur(np.asarray(m, np.float32), (0, 0), 2)
    return np.array(b, np.float32)[None, None] + m[..., None] * (np.array(a, np.float32) - np.array(b, np.float32))[None, None]


def _textures_gen(rng, folder: Path):
    """The old makers with random colours plus stripes, flat faces and mottles; floors may be flat or striped."""
    folder.mkdir(parents=True, exist_ok=True)
    c255 = lambda: tuple(int(255 * x) for x in _rand_rgb(rng, sat=(0.0, 1.0), val=(0.1, 1.0)))
    made = {
        "wood": RW.wood_planks(rng, base=_wood_base(rng)),
        "carpet": RW.carpet(rng, base=c255(), border=None if rng.random() < 0.6 else c255()),
        "tiles": RW.tiles(rng, n=int(rng.integers(2, 9)), base=c255(), grout=c255()),
        "plain": flat(rng, c255(), 256),
        "stripes": stripes(rng, a=c255(), b=c255()),
        "plaster": RW.plaster(rng, base=tuple(int(x) for x in rng.uniform(120, 245, 3))) if rng.random() < 0.5 else flat(rng, c255()),
        "cardboard": RW.cardboard(rng),
        "books": RW.books(rng),
        "fabric": RW.fabric(rng, base=c255()),
        "ball": RW.patterned_ball(rng, a=c255(), b=c255()),
        "mottle": mottle(rng, a=c255(), b=c255()),
        "stripes2": stripes(rng, a=c255(), b=c255()),
    }
    return _save_tex(made, folder)


def _save_tex(made, folder):
    files = {}
    for k, img in made.items():
        p = folder / f"{k}.png"
        cv2.imwrite(str(p), cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        files[k] = str(p)
    return files


def _textures_photo(rng, folder: Path, photo_dir: Path, slots):
    """TEST ONLY: each texture slot gets a real photograph (floors from floor photos, walls from wall photos, things and
    movers from fabric / item photos), cropped at random and brought to 512 px."""
    folder.mkdir(parents=True, exist_ok=True)
    pool = {k: sorted(photo_dir.glob(f"{k}__*.jpg")) for k in ("floor", "wall", "fabric", "item")}
    src = {"wood": "floor", "carpet": "floor", "tiles": "floor", "plain": "floor", "stripes": "floor", "plaster": "wall",
           "cardboard": "item", "books": "item", "fabric": "fabric", "ball": "fabric", "mottle": "fabric", "stripes2": "fabric"}
    made = {}
    for k in slots:
        ps = pool[src[k]]
        img = cv2.cvtColor(cv2.imread(str(ps[int(rng.integers(len(ps)))])), cv2.COLOR_BGR2RGB).astype(np.float32)
        h, w = img.shape[:2]
        c = int(min(h, w) * rng.uniform(0.5, 1.0))
        y, x = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
        made[k] = cv2.resize(img[y:y + c, x:x + c], (512, 512), interpolation=cv2.INTER_AREA)
    return _save_tex(made, folder)


def _path_gen(rng):
    """As _path, nearer and wider: centres 0.5-2.6 m ahead (approaches down to ~0.35 m), 0.05-1.0 m/s."""
    f = _path(rng)
    scale = float(rng.uniform(0.6, 1.2))
    shift = np.array([rng.uniform(-0.5, 0.3), rng.uniform(-0.3, 0.3)])
    return lambda t: np.maximum((f(t) - np.array([1.0, 0.0])) * scale + np.array([1.0, 0.0]) + shift, [0.3, -9])


def _mover_gen(rng, files, target_rgb=None):
    """Shapes as before, half-sizes log-uniform 3-30 cm (boxes of any aspect, up to 0.6 m long); plain in half the
    scenes, else a texture (stripes / mottle / ball / fabric / carpet / books / cardboard)."""
    kind = KINDS[int(rng.integers(len(KINDS)))]
    lu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    a = lu(0.03, 0.25)
    size = {GEOM.mjGEOM_SPHERE: [a, 0, 0], GEOM.mjGEOM_BOX: [lu(0.03, 0.3), lu(0.03, 0.3), lu(0.03, 0.25)],
            GEOM.mjGEOM_ELLIPSOID: [lu(0.03, 0.3), lu(0.03, 0.3), lu(0.03, 0.25)],
            GEOM.mjGEOM_CAPSULE: [a * 0.6, lu(0.02, 0.2), 0], GEOM.mjGEOM_CYLINDER: [a, lu(0.02, 0.25), 0]}[kind]
    half_h = {GEOM.mjGEOM_SPHERE: size[0], GEOM.mjGEOM_BOX: size[2], GEOM.mjGEOM_ELLIPSOID: size[2], GEOM.mjGEOM_CAPSULE: size[0] + size[1], GEOM.mjGEOM_CYLINDER: size[1]}[kind]
    look = None if rng.random() < 0.5 else str(rng.choice(["stripes2", "mottle", "ball", "fabric", "carpet", "books", "cardboard"]))
    rgba = _rand_rgb(rng, sat=(0.0, 1.0), val=(0.1, 1.0)) + [1.0] if target_rgb is None else list(target_rgb) + [1.0]
    walker = kind == GEOM.mjGEOM_BOX and rng.random() < 0.3
    return dict(kind=kind, size=[float(x) for x in size], half_h=float(half_h), look=look, rgba=rgba, walker=walker, path=_path_gen(rng),
                lift=float(rng.uniform(0.05, 0.25)) if rng.random() < 0.08 else 0.0)


# ------------------------------------------------------------------ the room
HARD_FROM = 2000  # seeds from here: the hard mix (user 2026-11-19); 1000-1149 unchanged


def scene(seed: int, tex_root: Path):
    rng = np.random.default_rng([seed, 42])
    gen = is_gen(seed)
    import os as _os
    photo = _os.environ.get("DG_PHOTO") if seed >= PHOTO_FROM else None
    assert seed < PHOTO_FROM or photo, "seeds >= PHOTO_FROM are the photo test set: set DG_PHOTO"
    if gen:
        files = _textures_gen(rng, tex_root / f"s{seed}")
    else:
        files = _textures(rng, tex_root / f"s{seed}")
    if photo:  # TEST ONLY: the same slots, real photographs
        files = _textures_photo(np.random.default_rng([seed, 77]), tex_root / f"s{seed}", Path(photo), sorted(set(files) | {"mottle", "stripes2", "stripes"}))
    t7t = ST.is_t7t(seed)  # design 055 T7t: visual styles (style_t7t.py); own rngs, other seeds unchanged
    if t7t:
        srng = np.random.default_rng([seed, 91])
        style = str(srng.choice(ST.STYLES, p=[0.25, 0.3, 0.25, 0.2]))
        files = _save_tex(ST.textures(srng, style), tex_root / f"s{seed}")
    mk = _mover_gen if gen else _mover
    target = mk(rng, files)
    rival = mk(rng, files) if rng.random() < 0.4 else None
    prng = np.random.default_rng([seed, 78]) if photo else None
    if gen and seed >= GEN_FROM + 160 and seed < PHOTO_FROM:
        # T7n camouflage (Bb called the twin's orange box 'floor' on 60 % of its pixels: floor-like colour + plain face):
        # in half of these scenes the target is plain and of the floor's or the walls' mean colour (x 0.7-1.3)
        crng = np.random.default_rng([seed, 79])
        if crng.random() < 0.5:
            src = str(crng.choice(["plain", "wood", "carpet", "tiles", "plaster"]))
            mean = cv2.imread(files[src]).reshape(-1, 3)[:, ::-1].mean(0) / 255.0
            target["rgba"] = [float(x) for x in np.clip(mean * crng.uniform(0.7, 1.3, 3), 0, 1)] + [1.0]
            target["look"] = None
            target["camo"] = src
    t7f = T7F_FROM <= seed < T7F_FROM + 100
    frng = np.random.default_rng([seed, 81]) if (t7f or t7t) else None
    if t7f or t7t:
        # T7f (design 055): the colour must not tell mover from still - plain movers of the floor's OR the walls' colour
        # (target 70 %, rival 50 %); the camouflage above is redrawn here (its own rng, other seeds unchanged)
        # (T7t: target 35 %, rival 30 %)
        for mv, pr in (((target, 0.7), (rival, 0.5)) if t7f else ((target, 0.35), (rival, 0.3))):
            if mv is None or frng.random() >= pr:
                continue
            src = str(frng.choice(["plain", "wood", "carpet", "tiles", "stripes", "plaster", "plaster"]))
            mean = cv2.imread(files[src]).reshape(-1, 3)[:, ::-1].mean(0) / 255.0
            mv["rgba"] = [float(x) for x in np.clip(mean * frng.uniform(0.75, 1.25, 3), 0, 1)] + [1.0]
            mv["look"] = None
            mv["camo"] = src
    t13c = T13C_FROM <= seed < T13C_FROM + 200
    if t13c:  # T13c: plain solid-colour movers (box 80 %) of any hue and size; stops anywhere (path time held 2-6 s, 60 %)
        crng = np.random.default_rng([seed, 131])
        clu = lambda lo, hi: float(np.exp(crng.uniform(np.log(lo), np.log(hi))))
        for mv, pr in ((target, 1.0), (rival, 0.5)):
            if mv is None or crng.random() >= pr:
                continue
            if crng.random() < 0.8:
                mv["kind"] = GEOM.mjGEOM_BOX
                mv["size"] = [clu(0.05, 0.3), clu(0.04, 0.2), clu(0.04, 0.2)]
                mv["half_h"] = mv["size"][2]
            mv["walker"], mv["lift"], mv["look"] = False, 0.0, None
            mv.pop("camo", None)
            mv["rgba"] = [float(x) for x in colorsys.hsv_to_rgb(crng.uniform(0, 1), crng.uniform(0.35, 1.0), crng.uniform(0.25, 0.95))] + [1.0]
            if crng.random() < 0.6:
                a0, d0, f0 = float(crng.uniform(0.0, 7.0)), float(crng.uniform(2.0, 6.0)), mv["path"]
                mv["path"] = (lambda f0, a0, d0: (lambda t: f0(t if t < a0 else a0 if t < a0 + d0 else t - d0)))(f0, a0, d0)
    if photo:  # TEST ONLY: photographic movers in 70 % (fabric / item photos), plain in 30 %
        for mv in (target, rival):
            if mv is not None:
                mv["look"] = str(prng.choice(["fabric", "ball", "mottle", "cardboard", "books"])) if prng.random() < 0.7 else None
    ts = np.arange(0, T.DURATION + 1e-6, 0.1)
    swept = np.array([target["path"](t) for t in ts] + ([rival["path"](t) for t in ts] if rival else []))
    hard = HARD_FROM <= seed < GEN_FROM or gen
    if gen:
        floor = rng.choice(["wood", "carpet", "tiles", "plain", "stripes"], p=[0.2, 0.15, 0.2, 0.3, 0.15])
        refl = {"wood": rng.uniform(0, 0.25), "tiles": rng.uniform(0, 0.4), "plain": rng.uniform(0, 0.2)}.get(floor, rng.uniform(0, 0.05))
    elif hard:
        # (user 2026-11-19, the net's known misses) more reflective floors, chequered tiles more often
        floor = rng.choice(["wood", "carpet", "tiles", "plain"], p=[0.3, 0.2, 0.35, 0.15])
        refl = {"wood": rng.uniform(0, 0.25), "tiles": rng.uniform(0.05, 0.4)}.get(floor, rng.uniform(0, 0.05))
    else:
        floor = rng.choice(["wood", "carpet", "tiles", "plain"])
        refl = {"wood": rng.uniform(0, 0.1), "tiles": rng.uniform(0, 0.2)}.get(floor, rng.uniform(0, 0.03))
    items = []
    for _ in range(int(rng.integers(3, 13 if gen else 11))):
        kind = [GEOM.mjGEOM_BOX, GEOM.mjGEOM_BOX, GEOM.mjGEOM_CYLINDER, GEOM.mjGEOM_SPHERE][int(rng.integers(4))]
        sx, sy, sz = rng.uniform(0.04, 0.4), rng.uniform(0.04, 0.5), rng.uniform(0.03, 0.45)
        if gen and rng.random() < 0.3:  # big furniture / pillars
            sx, sy, sz = rng.uniform(0.1, 0.6), rng.uniform(0.1, 0.8), rng.uniform(0.2, 0.9)
        # hard scenes: half the still things right beside the movers' path (0-10 cm clear of it): in the 140 first
        # scenes none came closer than 12 cm, and the net merged still things next to the target (wood_circle f123)
        near = hard and rng.random() < 0.5
        for _try in range(60 if near else 30):
            p = np.array([rng.uniform(0.5, 3.5), rng.uniform(-2.0, 2.0)])
            reach = np.hypot(sx, sy) + 0.12
            gap = np.linalg.norm(swept - p, axis=1).min()
            if gap > reach and (not near or gap < reach + 0.10) and np.hypot(*p) > reach + (0.25 if gen else 0.6):
                break
        else:
            continue
        size = {GEOM.mjGEOM_BOX: [sx, sy, sz], GEOM.mjGEOM_CYLINDER: [sx, sz, 0], GEOM.mjGEOM_SPHERE: [sx, 0, 0]}[kind]
        z = {GEOM.mjGEOM_SPHERE: sx}.get(kind, sz)
        r = rng.random()
        look = target["rgba"] if r < 0.15 else (rng.choice(["cardboard", "books", "fabric", "wood"]) if r < 0.45 else _rand_rgb(rng) + [1.0])
        if gen and r >= 0.15:
            look = str(rng.choice(["cardboard", "books", "fabric", "wood", "stripes", "stripes2", "mottle", "plaster"])) if r < 0.5 else _rand_rgb(rng, sat=(0.0, 1.0), val=(0.1, 1.0)) + [1.0]
        if photo and not isinstance(look, str) and prng.random() < 0.8:
            look = str(prng.choice(["cardboard", "books", "fabric", "wood", "plaster"]))
        items.append((kind, [float(p[0]), float(p[1]), float(z)], [float(x) for x in size], look))
    if t7f or t7t:
        # T7f: more clutter of every shape; half of it plain in a mover's colour (x 0.85-1.15): still things that look
        # like the movers, so only motion can tell them apart
        mcols = [m["rgba"][:3] for m in (target, rival) if m is not None]
        shapes = [GEOM.mjGEOM_BOX, GEOM.mjGEOM_BOX, GEOM.mjGEOM_CYLINDER, GEOM.mjGEOM_SPHERE, GEOM.mjGEOM_ELLIPSOID, GEOM.mjGEOM_CAPSULE]
        for _ in range(int(frng.integers(4, 10))):
            kind = shapes[int(frng.integers(len(shapes)))]
            sx, sy, sz = frng.uniform(0.04, 0.35), frng.uniform(0.04, 0.4), frng.uniform(0.04, 0.4)
            for _try in range(40):
                p = np.array([frng.uniform(0.4, 3.5), frng.uniform(-2.0, 2.0)])
                reach = np.hypot(sx, sy) + 0.12
                if np.linalg.norm(swept - p, axis=1).min() > reach and np.hypot(*p) > reach + 0.25:
                    break
            else:
                continue
            size = {GEOM.mjGEOM_BOX: [sx, sy, sz], GEOM.mjGEOM_CYLINDER: [sx, sz, 0], GEOM.mjGEOM_SPHERE: [sx, 0, 0],
                    GEOM.mjGEOM_ELLIPSOID: [sx, sy, sz], GEOM.mjGEOM_CAPSULE: [min(sx, sy), sz, 0]}[kind]
            z = {GEOM.mjGEOM_SPHERE: sx, GEOM.mjGEOM_CAPSULE: min(sx, sy) + sz}.get(kind, sz)
            r = frng.random()
            if r < 0.5:
                look = [float(x) for x in np.clip(np.array(mcols[int(frng.integers(len(mcols)))]) * frng.uniform(0.85, 1.15, 3), 0, 1)] + [1.0]
            elif r < 0.75:
                look = _rand_rgb(frng, sat=(0.0, 1.0), val=(0.1, 1.0)) + [1.0]
            else:
                look = str(frng.choice(["cardboard", "books", "fabric", "wood", "stripes", "stripes2", "mottle", "plaster"]))
            items.append((kind, [float(p[0]), float(p[1]), float(z)], [float(x) for x in size], look))
    walls = dict(back=float(rng.uniform(2.6, 4.0)), side=float(rng.choice([-1, 1]) * rng.uniform(1.3, 2.5)), have=rng.random() < 0.85)
    lights = dict(win_dir=[float(rng.uniform(-0.3, 0.4)), float(rng.uniform(0.5, 1.0) * rng.choice([-1, 1])), float(-rng.uniform(0.3, 0.8))],
                  win=float(rng.uniform(0.08, 0.55 if hard else 0.35)), lamp_pos=[float(rng.uniform(0.5, 2.5)), float(rng.uniform(-1, 1)), float(rng.uniform(1.6, 2.4))],
                  lamp=float(rng.uniform(0.05, 0.3)), head=float(rng.uniform(0.18, 0.42)), amb=float(rng.uniform(0.12, 0.3)), drift=rng.random() < 0.3)
    floor_m = float(rng.uniform(0.8, 2.5))
    if gen:  # wider lighting; walls may be any flat colour or stripes; shadows sometimes off; another field of view and rate
        lights.update(win=float(rng.uniform(0.0, 0.7)), lamp=float(rng.uniform(0.0, 0.4)), head=float(rng.uniform(0.1, 0.6)),
                      amb=float(rng.uniform(0.05, 0.45)), shadows=bool(rng.random() < 0.8))
        walls["look"] = str(rng.choice(["plaster", "plaster", "stripes", "carpet"]))
        walls["both"] = bool(rng.random() < 0.3)
        floor_m = float(rng.uniform(0.5, 3.0))

    if t7f:  # T7f: lighting from very dim to bright; a slow global brightness change in every scene (+-10..35 %, 4-20 s)
        lights.update(win=float(frng.uniform(0.0, 0.8)), lamp=float(frng.uniform(0.0, 0.5)), head=float(frng.uniform(0.08, 0.7)),
                      amb=float(frng.uniform(0.03, 0.5)), drift_amp=float(frng.uniform(0.1, 0.35)),
                      drift_w=float(2 * np.pi / frng.uniform(4.0, 20.0)), drift_ph=float(frng.uniform(0, 2 * np.pi)))

    gloss = None
    if t13c:  # T13c: apartment-like floors and plain walls, tables on thin legs, plain still boxes, hard shadows, gloss
        floor = str(crng.choice(["plain", "wood", "carpet", "tiles", "stripes"], p=[0.35, 0.35, 0.1, 0.1, 0.1]))
        refl = float(crng.uniform(0.0, 0.08))
        if crng.random() < 0.5:
            gloss = dict(floor_refl=float(crng.uniform(0.1, 0.5)), spec=float(crng.uniform(0.3, 0.9)), shin=float(crng.uniform(0.4, 1.0)))
            refl = gloss["floor_refl"]
        if crng.random() < 0.5:
            walls["look"] = "plaster" if crng.random() < 0.3 else "plain"
        for _ in range(int(crng.integers(1, 3)) if crng.random() < 0.75 else 0):  # tables / chairs: a top on 4 thin legs
            hx, hy, top = crng.uniform(0.15, 0.5), crng.uniform(0.15, 0.4), crng.uniform(0.3, 0.75)
            lr = crng.uniform(0.01, 0.03)
            for _try in range(40):
                p = np.array([crng.uniform(0.5, 3.5), crng.uniform(-2.0, 2.0)])
                legs = [p + np.array([sx * (hx - lr), sy * (hy - lr)]) for sx in (-1, 1) for sy in (-1, 1)]
                if all(np.linalg.norm(swept - q, axis=1).min() > 0.12 + lr for q in legs) and min(np.hypot(*q) for q in legs) > 0.4:
                    break
            else:
                continue
            look = _rand_rgb(crng, sat=(0.0, 0.8), val=(0.1, 0.9)) + [1.0] if crng.random() < 0.6 else str(crng.choice(["wood", "plaster"]))
            for q in legs:
                items.append((GEOM.mjGEOM_CYLINDER if crng.random() < 0.5 else GEOM.mjGEOM_BOX, [float(q[0]), float(q[1]), float(top / 2)],
                              [float(lr), float(top / 2), 0.0], look))
            items[-4:] = [(k, pos, (sz if k == GEOM.mjGEOM_CYLINDER else [sz[0], sz[0], sz[1]]), lk) for k, pos, sz, lk in items[-4:]]
            items.append((GEOM.mjGEOM_BOX, [float(p[0]), float(p[1]), float(top)], [float(hx), float(hy), float(crng.uniform(0.01, 0.025))], look))
        for _ in range(int(crng.integers(2, 6))):  # plain still boxes of saturated colours (the twin's furniture blocks)
            sx, sy, sz = clu(0.05, 0.3), clu(0.05, 0.3), clu(0.05, 0.3)
            for _try in range(40):
                p = np.array([crng.uniform(0.4, 3.5), crng.uniform(-2.0, 2.0)])
                if np.linalg.norm(swept - p, axis=1).min() > np.hypot(sx, sy) + 0.1 and np.hypot(*p) > np.hypot(sx, sy) + 0.6:
                    break
            else:
                continue
            items.append((GEOM.mjGEOM_BOX, [float(p[0]), float(p[1]), float(sz)], [float(sx), float(sy), float(sz)],
                          [float(x) for x in colorsys.hsv_to_rgb(crng.uniform(0, 1), crng.uniform(0.2, 1.0), crng.uniform(0.2, 0.95))] + [1.0]))
        lights.update(shadows=True, softness=float(crng.uniform(0.0, 0.3)), tint_win=[1.0, 1.0, 1.0], tint_lamp=[1.0, 1.0, 1.0],
                      sun=(dict(dir=[float(crng.uniform(-0.5, 0.5)), float(crng.uniform(-1, 1)), float(-crng.uniform(0.3, 1.0))], v=float(crng.uniform(0.2, 0.7)))
                           if crng.random() < 0.5 else None))
    if t7t:  # T7t: textured camouflage, more shapes / sizes, glossy floors, tinted lights, hard shadows, the camera's look
        trng = np.random.default_rng([seed, 92])
        for mv, pr in ((target, 0.25), (rival, 0.25)):
            if mv is not None and trng.random() < pr:  # the mover wears the floor's or a wall's own texture
                mv["look"] = str(floor) if trng.random() < 0.6 else walls.get("look", "plaster")
                mv["camo"] = "tex_" + mv["look"]
        for mv in (target, rival):
            if mv is not None and trng.random() < 0.5:  # flatter / taller / longer / bigger movers
                sc = np.exp(trng.uniform(np.log(0.5), np.log(2.0), 3))
                k = mv["kind"]
                sz = np.array(mv["size"])
                sz = np.maximum(sz * (sc if k in (GEOM.mjGEOM_BOX, GEOM.mjGEOM_ELLIPSOID) else np.r_[sc[0], sc[1], 1.0]), [0.015, 0.0, 0.0])
                sz[1:] = np.where(np.array(mv["size"][1:]) > 0, np.maximum(sz[1:], 0.015), 0)
                sz = np.minimum(sz, 0.45)
                mv["size"] = [float(x) for x in sz]
                mv["half_h"] = float({GEOM.mjGEOM_SPHERE: sz[0], GEOM.mjGEOM_BOX: sz[2], GEOM.mjGEOM_ELLIPSOID: sz[2], GEOM.mjGEOM_CAPSULE: sz[0] + sz[1], GEOM.mjGEOM_CYLINDER: sz[1]}[k])
        for _ in range(int(trng.integers(2, 7))):  # poles, floor mats (flat still edges), big round things
            kind, size, z = {0: (GEOM.mjGEOM_CYLINDER, None, None), 1: (GEOM.mjGEOM_BOX, None, None), 2: (GEOM.mjGEOM_ELLIPSOID, None, None)}[int(trng.integers(3))]
            if kind == GEOM.mjGEOM_CYLINDER:
                r, hh = trng.uniform(0.01, 0.04), trng.uniform(0.15, 0.6); size, z = [r, hh, 0], hh; reach = r + 0.12
            elif kind == GEOM.mjGEOM_BOX:
                sx, sy, sz_ = trng.uniform(0.2, 0.8), trng.uniform(0.2, 0.9), trng.uniform(0.002, 0.01); size, z = [sx, sy, sz_], sz_; reach = 0.0
            else:
                sx, sy, sz_ = trng.uniform(0.1, 0.4), trng.uniform(0.1, 0.4), trng.uniform(0.1, 0.35); size, z = [sx, sy, sz_], sz_; reach = np.hypot(sx, sy) + 0.12
            for _try in range(40):
                p = np.array([trng.uniform(0.4, 3.5), trng.uniform(-2.0, 2.0)])
                if (reach == 0.0 or np.linalg.norm(swept - p, axis=1).min() > reach) and np.hypot(*p) > max(reach, 0.3) + 0.25:
                    break
            else:
                continue
            look = str(trng.choice(list(files))) if trng.random() < 0.6 else _rand_rgb(trng, sat=(0.0, 1.0), val=(0.05, 1.0)) + [1.0]
            items.append((kind, [float(p[0]), float(p[1]), float(z)], [float(x) for x in size], look))
        if trng.random() < 0.4:
            gloss = dict(floor_refl=float(trng.uniform(0.15, 0.6)), spec=float(trng.uniform(0.4, 1.0)), shin=float(trng.uniform(0.5, 1.0)))
            refl = gloss["floor_refl"]
        tint = lambda: [float(x) for x in np.clip(np.exp(trng.normal(0, 0.15, 3)), 0.6, 1.4)]
        lights.update(win=float(trng.uniform(0.0, 0.9)), lamp=float(trng.uniform(0.0, 0.6)), head=float(trng.uniform(0.06, 0.7)),
                      amb=float(trng.uniform(0.02, 0.5)), shadows=bool(trng.random() < 0.85), tint_win=tint(), tint_lamp=tint(),
                      softness=float(trng.uniform(0.0, 0.6)),
                      sun=(dict(dir=[float(trng.uniform(-0.5, 0.5)), float(trng.uniform(-1, 1)), float(-trng.uniform(0.3, 1.0))], v=float(trng.uniform(0.2, 0.7)))
                           if trng.random() < 0.3 else None))
        if trng.random() < 0.5:
            lights.update(drift_amp=float(trng.uniform(0.05, 0.3)), drift_w=float(2 * np.pi / trng.uniform(4.0, 20.0)), drift_ph=float(trng.uniform(0, 2 * np.pi)))
        if ST.is_v3(seed):
            # T7t3: big plain movers (box faces without texture, any colour, often the floor's / a wall's), dark plain
            # floors (navy / floor-like) as still negatives
            vrng = np.random.default_rng([seed, 95])
            lu = lambda lo, hi: float(np.exp(vrng.uniform(np.log(lo), np.log(hi))))
            if vrng.random() < 0.4:
                h = vrng.uniform(190, 250) / 2 if vrng.random() < 0.6 else vrng.uniform(0, 180)
                rgb = cv2.cvtColor(np.uint8([[[h, vrng.uniform(80, 255), vrng.uniform(20, 80)]]]), cv2.COLOR_HSV2RGB)[0, 0]
                cv2.imwrite(files["plain"], cv2.cvtColor(np.clip(flat(vrng, rgb, 256), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
                floor = "plain"
                if vrng.random() < 0.5:
                    gloss = dict(floor_refl=float(vrng.uniform(0.1, 0.5)), spec=float(vrng.uniform(0.3, 0.9)), shin=float(vrng.uniform(0.4, 1.0)))
                    refl = gloss["floor_refl"]
            for mv, pr in ((target, 0.75), (rival, 0.5)):
                if mv is None or vrng.random() >= pr:
                    continue
                if vrng.random() < 0.6:
                    mv["kind"] = GEOM.mjGEOM_BOX
                    mv["size"] = [lu(0.06, 0.35), lu(0.06, 0.35), lu(0.05, 0.3)]
                    mv["half_h"] = mv["size"][2]
                    mv["walker"] = False
                mv["look"] = None
                if vrng.random() < 0.4:
                    src = str(vrng.choice(["plain", str(floor), walls.get("look", "plaster")]))
                    mean = cv2.imread(files[src]).reshape(-1, 3)[:, ::-1].mean(0) / 255.0
                    mv["rgba"] = [float(x) for x in np.clip(mean * vrng.uniform(0.8, 1.2, 3), 0, 1)] + [1.0]
                    mv["camo"] = src
                else:
                    mv["rgba"] = _rand_rgb(vrng, sat=(0.0, 1.0), val=(0.05, 1.0)) + [1.0]
                    mv.pop("camo", None)
        cam_look = ST.camera_params(np.random.default_rng([seed, 93]), style, mild=ST.is_v3(seed))

    def edit(spec):
        mats = {}

        def mat(name, rep=1.0):
            if name not in mats:
                t = spec.add_texture(name=f"tex_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=files[name])
                m = spec.add_material(name=f"mat_{name}", texuniform=True, texrepeat=[rep, rep], specular=gloss["spec"] if gloss else 0.15, shininess=gloss["shin"] if gloss else 0.3)
                m.textures = ["", f"tex_{name}"] + [""] * 8
                mats[name] = m.name
            return mats[name]

        texture = next(x for x in spec.textures if x.name == "groundplane")
        texture.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
        texture.file = files[floor]
        material = next(x for x in spec.materials if x.name == "groundplane")
        material.texrepeat = [RW.FLOOR_REP / floor_m] * 2
        material.specular, material.shininess, material.texuniform = (gloss["spec"], gloss["shin"], True) if gloss else (0.15, 0.3, True)
        material.reflectance = float(refl)
        wb = spec.worldbody
        if walls["have"]:
            wl = walls.get("look", "plaster")
            wb.add_geom(type=GEOM.mjGEOM_BOX, pos=[walls["back"], 0, 1.0], size=[0.02, 3.0, 1.0], material=mat(wl), contype=0, conaffinity=0)
            wb.add_geom(type=GEOM.mjGEOM_BOX, pos=[1.0, walls["side"], 1.0], size=[3.0, 0.02, 1.0], material=mat(wl), contype=0, conaffinity=0)
            if walls.get("both"):
                wb.add_geom(type=GEOM.mjGEOM_BOX, pos=[1.0, -walls["side"], 1.0], size=[3.0, 0.02, 1.0], material=mat("plaster"), contype=0, conaffinity=0)
        for kind, pos, size, look in items:
            g = dict(type=kind, pos=pos, size=size, contype=0, conaffinity=0)
            if isinstance(look, str):
                g["material"] = mat(look, 2.0)
            else:
                g["rgba"] = look
            wb.add_geom(**g)
        for name, mv in (("target", target), ("rival", rival)):
            if mv is not None and mv["look"] is not None:
                mat(mv["look"], 2.0)
        win = wb.add_light(pos=[1.0, -2.5, 1.4], dir=lights["win_dir"], diffuse=[lights["win"]] * 3, castshadow=lights.get("shadows", True))
        win.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        lamp = wb.add_light(pos=lights["lamp_pos"], dir=[0, 0, -1], diffuse=[lights["lamp"], lights["lamp"] * 0.85, lights["lamp"] * 0.6], castshadow=True, cutoff=70, exponent=2)
        lamp.type = mujoco.mjtLightType.mjLIGHT_SPOT
        for l in (win, lamp):
            l.softness = lights.get("softness", 0.5)
        if "tint_win" in lights:  # T7t: tinted lights, sometimes a hard 'sun'
            win.diffuse = [lights["win"] * x for x in lights["tint_win"]]
            lamp.diffuse = [lights["lamp"] * x for x in lights["tint_lamp"]]
            if lights.get("sun"):
                sun = wb.add_light(pos=[0, 0, 3], dir=lights["sun"]["dir"], diffuse=[lights["sun"]["v"]] * 3, castshadow=True)
                sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
                sun.softness = 0.0
        spec.visual.quality.shadowsize = 4096
        spec.visual.headlight.diffuse = [lights["head"]] * 3
        spec.visual.headlight.ambient = [lights["amb"]] * 3
        # the movers (no default clutter: track_sim.build_model's fixed boxes are not used here)
        for name in ("rival", "target"):
            b = wb.add_body(name=name, mocap=True, pos=[5, 0, 0.2] if name == "rival" else [1, 0, 0.2])
            b.add_geom(type=GEOM.mjGEOM_SPHERE, size=[0.04, 0, 0], rgba=[1, 1, 1, 1], contype=0, conaffinity=0)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * T.WIDTH, 2 * T.HEIGHT

    spec = mujoco.MjSpec.from_file(str(T.SCENE))
    edit(spec)
    model = spec.compile()
    geoms = {}
    for name, mv in (("target", target), ("rival", rival)):
        g = int(model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)])
        geoms[name] = g
        if mv is None:
            continue
        model.geom_type[g], model.geom_size[g], model.geom_rgba[g] = mv["kind"], mv["size"], mv["rgba"]
        if mv["look"] is not None:
            model.geom_matid[g] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"mat_{mv['look']}")
            model.geom_rgba[g] = [1, 1, 1, 1]
    info = dict(floor=str(floor), refl=float(refl), n_items=len(items), rival=rival is not None, target_kind=int(target["kind"]),
                target_walker=bool(target["walker"]), target_look=str(target["look"]), lights=lights, gen=gen, photo=bool(photo),
                target_size=target["size"])
    if t13c:
        info["t13c"] = True
    if t7t:
        info["t7t"] = dict(style=style, gloss=gloss, cam=cam_look, target_camo=target.get("camo"))
    if gen:
        info["fovy_short"] = float(rng.uniform(34.0, 50.0))  # the camera's field of view on its short (360 px) side, deg
        info["fps"] = float(rng.uniform(12.0, 17.0))
    return model, geoms, target, rival, info, rng


# ------------------------------------------------------------------ the robot's own motion
def trunk_plan(rng):
    """Segments of 1-4 s: stand / walk (vx) / turn (vyaw) / both; a gait (bob, sway, pitch) while moving."""
    segs, t = [], 0.0
    while t < T.DURATION + 1:
        d = float(rng.uniform(1, 4))
        mode = rng.choice(["stand", "walk", "turn", "both"], p=[0.35, 0.25, 0.2, 0.2])
        vx = float(rng.uniform(-0.15, 0.25)) if mode in ("walk", "both") else 0.0
        w = float(rng.uniform(-0.8, 0.8)) if mode in ("turn", "both") else 0.0
        segs.append((t, t + d, vx, w))
        t += d
    gait = dict(f=float(rng.uniform(1.5, 2.5)), bob=float(rng.uniform(0.002, 0.006)), roll=np.radians(rng.uniform(0.5, 2.5)), pitch=np.radians(rng.uniform(0.3, 1.5)))
    return segs, gait


def trunk_plan_gen(rng):
    """T7n: as trunk_plan with a wider gait (bob 2-12 mm, roll 0.5-4 deg, pitch 0.3-3 deg, 1.5-3 Hz) and faster turns."""
    segs, t = [], 0.0
    while t < T.DURATION + 1:
        d = float(rng.uniform(1, 4))
        mode = rng.choice(["stand", "walk", "turn", "both"], p=[0.3, 0.25, 0.2, 0.25])
        vx = float(rng.uniform(-0.15, 0.3)) if mode in ("walk", "both") else 0.0
        w = float(rng.uniform(-1.2, 1.2)) if mode in ("turn", "both") else 0.0
        segs.append((t, t + d, vx, w))
        t += d
    gait = dict(f=float(rng.uniform(1.5, 3.0)), bob=float(rng.uniform(0.002, 0.012)), roll=np.radians(rng.uniform(0.5, 4.0)), pitch=np.radians(rng.uniform(0.3, 3.0)))
    return segs, gait


class Trunk:
    def __init__(self, model, data, segs, gait):
        self.m, self.d, self.segs, self.gait = model, data, segs, gait
        self.x0 = data.qpos[:7].copy()
        self.xy, self.yaw, self.last_t = self.x0[:2].copy(), 0.0, 0.0
        q = self.x0[3:7]
        self.yaw0 = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        self.phase = 0.0

    def at(self, t):
        dt = t - self.last_t
        self.last_t = t
        vx, w = next(((s[2], s[3]) for s in self.segs if s[0] <= t < s[1]), (0.0, 0.0))
        moving = abs(vx) > 1e-6 or abs(w) > 1e-6
        self.yaw += w * dt
        heading = self.yaw0 + self.yaw
        self.xy += vx * dt * np.array([np.cos(heading), np.sin(heading)])
        if moving:
            self.phase += 2 * np.pi * self.gait["f"] * dt
        g = self.gait if moving else dict(bob=0, roll=0, pitch=0)
        z = self.x0[2] + g["bob"] * np.cos(2 * self.phase)
        roll, pitch = g["roll"] * np.sin(self.phase), g["pitch"] * np.sin(2 * self.phase)
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array([roll, pitch, heading]), "xyz")
        self.d.qpos[:3] = [self.xy[0], self.xy[1], z]
        self.d.qpos[3:7] = quat


def _cam_pose(data, head):
    """World camera pose in cv2 axes: R_cw (world -> camera), c (centre)."""
    return S @ data.cam_xmat[head.cam].reshape(3, 3).T, data.cam_xpos[head.cam].copy()


# ------------------------------------------------------------------ one scene
def make(seed: int, out: Path):
    model, geoms, target, rival, info, rng = scene(seed, out / "tex")
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("STAND").qpos
    mujoco.mj_forward(model, data)
    head = T.Head(model, data)
    fps = info.get("fps", FPS)
    if "fovy_short" in info:  # T7n: another lens (the short side's field of view), K to match
        fx = (T.WIDTH / 2) / np.tan(np.radians(info["fovy_short"] / 2))
        model.cam_fovy[head.cam] = np.degrees(2 * np.arctan((T.HEIGHT / 2) / fx))
        head.K = np.array([[fx, 0, T.WIDTH / 2], [0, fx, T.HEIGHT / 2], [0, 0, 1.0]])
    segs, gait = (trunk_plan_gen if info.get("gen") else trunk_plan)(rng)
    trunk = Trunk(model, data, segs, gait)
    sensors = RobotSensors(model, data, head, np.random.default_rng([seed, 36]), fps)
    sensors.tick(0.0)
    sensors.read(0.0)
    sensors.prev_pose = None
    seg_r = mujoco.Renderer(model, height=T.HEIGHT, width=T.WIDTH)
    seg_r.enable_segmentation_rendering()
    plain_r = mujoco.Renderer(model, height=T.HEIGHT, width=T.WIDTH)
    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    robot_bodies = {b for b in range(model.nbody) if model.body_rootid[b] == 1}
    walk = H_walk = None
    on_drift = RW.drift if info["lights"]["drift"] else None
    if "drift_amp" in info["lights"]:  # T7f: its own amplitude and period
        L = info["lights"]
        base = (model.light_diffuse.copy(), model.vis.headlight.diffuse.copy(), model.vis.headlight.ambient.copy())

        def on_drift(model, t, base=base, L=L):
            k = 1.0 + L["drift_amp"] * np.sin(L["drift_w"] * t + L["drift_ph"])
            model.light_diffuse[:] = base[0] * k
            model.vis.headlight.diffuse[:] = base[1] * k
            model.vis.headlight.ambient[:] = base[2] * k
    cam_rng = np.random.default_rng([seed, 94])
    dt = 1.0 / fps
    substeps = max(1, round(T.SERVO_HZ * dt))
    err = np.zeros(2)  # the follower's aim error (rad, slowly wandering)
    look_until, look_goal = -1.0, None
    rec = {k: [] for k in ("rgb", "label", "rel", "step", "normal", "height", "cov", "R_true", "t_true", "target_uv", "target_vis", "trunk_xy", "head_q")}
    prev_pose = None
    n = int(T.DURATION * fps)
    for frame in range(n):
        t = frame * dt
        for name, mv in (("target", target), ("rival", rival)):
            if mv is None:
                continue
            xy = mv["path"](t)
            z = mv["half_h"] + (mv["lift"] * (0.5 + 0.5 * np.sin(2.3 * t)) if mv["lift"] else 0.0)
            data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]] = [xy[0], xy[1], z]
            if mv["walker"]:
                ph = np.sin(4.0 * t)
                s0 = np.array(mv["size"])
                model.geom_size[geoms[name]] = [s0[0] * (1 + 0.4 * ph), s0[1] * (1 - 0.3 * ph), s0[2]]
        if on_drift:
            on_drift(model, t)
        trunk.at(t)
        mujoco.mj_forward(model, data)
        # the picture: as track_sim (sharp render, area-averaged); stored at half size; noise is added when training
        fine = head.rgb_sharp().astype(np.float32)
        rgb = cv2.resize(fine, (T.WIDTH, T.HEIGHT), interpolation=cv2.INTER_AREA)
        # labels from the truth
        seg_r.update_scene(data, camera=head.cam)
        sg = seg_r.render()
        gid, gtype = sg[..., 0], sg[..., 1]
        is_geom = gtype == mujoco.mjtObj.mjOBJ_GEOM
        cls = np.zeros(gid.shape, np.uint8)
        body_of = np.where(is_geom & (gid >= 0), model.geom_bodyid[np.clip(gid, 0, model.ngeom - 1)], -1)
        cls[is_geom] = 3
        cls[is_geom & (gid == floor_geom)] = 2
        cls[np.isin(body_of, list(robot_bodies))] = 4
        still_mv = set()
        for name, mv in (("target", target), ("rival", rival)):
            if mv is not None:
                # T13c: a mover stopped for >= 0.6 s is a still thing (class 3); its shadow is then not moving light
                if info.get("t13c") and t >= 0.6 and all(np.linalg.norm(np.asarray(mv["path"](t - 0.05 * k)) - np.asarray(mv["path"](t - 0.05 * (k + 1)))) < 0.001 for k in range(12)):
                    still_mv.add(name)
                cls[is_geom & (gid == geoms[name])] = 3 if name in still_mv else 1
        # the movers' own light: their shadows and reflections, i.e. what changes when they are taken away, apart from
        # their own pixels (a still thing's shadow does not move and is not wanted here)
        plain_r.update_scene(data, camera=head.cam)
        with_movers = plain_r.render().astype(np.float32)
        kept = data.mocap_pos.copy()
        if still_mv:  # T13c: only the moving movers are taken away
            for name in ("target", "rival"):
                if name not in still_mv:
                    data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]] = [0.0, 0.0, -50.0]
        else:
            data.mocap_pos[:] = [0.0, 0.0, -50.0]
        mujoco.mj_kinematics(model, data)
        plain_r.update_scene(data, camera=head.cam)
        without = plain_r.render().astype(np.float32)
        data.mocap_pos[:] = kept
        mujoco.mj_kinematics(model, data)
        light = (np.abs(with_movers - without).max(-1) > LIGHT_DIFF) & ((cls & 7) != 1)
        if still_mv:
            light &= ~np.isin(gid, [geoms[n] for n in still_mv]) | ~is_geom
        label = cls | (light.astype(np.uint8) << 3)
        # the sensors' camera step: rotation from the robot's own sensors; translation, floor from the truth + errors
        rel, step_head, normal_k, height_k = sensors.read(t)
        R_cw, c = _cam_pose(data, head)
        if prev_pose is None:
            R_true, t_true = np.eye(3), np.zeros(3)
        else:
            R_true = R_cw @ prev_pose[0].T
            t_true = R_cw @ (prev_pose[1] - c)
        moved = 0.0 if prev_pose is None else float(np.linalg.norm(trunk_disp))
        step = t_true + rng.normal(0, 1, 3) * np.sqrt(np.diag(declared_cov(sensors))[3:]) + (rng.normal(0, ODO_SCALE_SD) * t_true if moved > 0 else 0) + rng.normal(0, ODO_SD, 3) * (moved > 0)
        down = R_cw @ np.array([0.0, 0.0, -1.0])
        tilt = cv2.Rodrigues(rng.normal(0, TILT_SD, 3))[0]
        normal = tilt @ down
        height = float(c[2] + rng.normal(0, HEIGHT_SD))
        cov = declared_cov(sensors)
        cov[3:, 3:] += np.eye(3) * (ODO_SD**2 + (ODO_SCALE_SD * np.linalg.norm(t_true)) ** 2) * (moved > 0)
        prev_pose = (R_cw, c)
        if "t7t" in info:  # T7t: the camera's look on the stored picture (labels untouched)
            rgb = ST.apply(cv2.resize(rgb, HALF, interpolation=cv2.INTER_AREA), info["t7t"]["cam"], R_true, head.K[0, 0] * HALF[0] / T.WIDTH, cam_rng)
        tu, tv, vis = head.project(data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")]])
        for k, v in (("rgb", cv2.resize(rgb, HALF, interpolation=cv2.INTER_AREA).astype(np.uint8)),
                     ("label", _half_label(label)), ("rel", rel), ("step", step), ("normal", normal), ("height", height), ("cov", cov),
                     ("R_true", R_true), ("t_true", t_true), ("target_uv", (tu, tv)), ("target_vis", vis), ("trunk_xy", trunk.xy.copy()),
                     ("head_q", [data.qpos[a] for a in head.qadr])):
            rec[k].append(np.asarray(v))
        # the head: follows the target with a tracker's error, or looks around for a while
        err = 0.95 * err + rng.normal(0, np.radians(0.7), 2)
        if t >= look_until and rng.random() < 0.02:
            look_until = t + float(rng.uniform(0.7, 2.5))
            look_goal = head.home + np.array([rng.uniform(-0.4, 0.6), rng.uniform(-1.2, 1.2)])
        if t < look_until:
            head.target = look_goal
        else:
            aim = data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")]] - data.cam_xpos[head.cam]
            aim /= np.linalg.norm(aim)
            side = np.cross(aim, [0, 0, 1.0])
            side /= max(np.linalg.norm(side), 1e-9)
            up = np.cross(side, aim)
            aim = aim + err[0] * side + err[1] * up
            head.steer(aim / np.linalg.norm(aim))
        before = data.qpos[:2].copy()
        for i in range(substeps):
            ts = t + (i + 1) * dt / substeps
            head.servo_tick()
            trunk.at(ts)
            mujoco.mj_kinematics(model, data)
            sensors.tick(ts)
        trunk_disp = data.qpos[:2] - before
    arrays = {k: np.stack(v) for k, v in rec.items()}
    K_half = head.K.copy()
    K_half[:2] *= 0.5
    np.savez_compressed(out / f"s{seed}.npz", K_full=head.K, K_half=K_half, info=np.array(repr(info)), **arrays)
    return arrays, info


def _half_label(label):
    """Half size by the majority of each 2x2 block's class, light if any of the four is."""
    h, w = label.shape
    b = label[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4)
    cls = b & 7
    counts = np.stack([(cls == k).sum(-1) for k in range(5)], -1)
    # a moving solid wins ties (small things must not vanish at half size)
    counts[..., 1] = counts[..., 1] * 2 + (counts[..., 1] > 0)
    out = counts.argmax(-1).astype(np.uint8)
    return out | ((b & 8).max(-1) > 0).astype(np.uint8) << 3


def preview(arrays, path, frames=(0, 45, 90, 135, 179)):
    """Each chosen frame: picture | labels (moving red, floor blue-grey, still green, robot yellow, light white dots)."""
    col = np.array([[30, 30, 30], [230, 40, 40], [90, 110, 150], [60, 160, 70], [230, 200, 40]], np.uint8)
    rows = []
    for f in frames:
        f = min(f, len(arrays["rgb"]) - 1)
        rgb, lab = arrays["rgb"][f], arrays["label"][f]
        c = col[lab & 7].copy()
        light = (lab & 8) > 0
        c[light] = (0.5 * c[light] + 0.5 * 255).astype(np.uint8)
        pair = np.hstack([rgb, np.full((rgb.shape[0], 3, 3), 255, np.uint8), c])
        cv2.putText(pair, f"f{f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        rows.append(pair)
    cv2.imwrite(str(path), cv2.cvtColor(np.hstack(rows), cv2.COLOR_RGB2BGR))
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for a in sys.argv[2:]:
        seed = int(a)
        assert seed >= 1000, "training seeds start at 1000 (evaluation runs use 300-321)"
        arrays, info = make(seed, out)
        print(seed, info, flush=True)
        print(preview(arrays, out / f"s{seed}_preview.png"), flush=True)
