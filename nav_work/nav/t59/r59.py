"""t59/r59.py: shape-aware mover for the truth / pose tools (render44.build replaced in this process only; seg44/render44.py untouched).
Mover key "shape" (T59 body_server patch): absent / "box" = render44.build unchanged; "cylinder" (radius lx/2, height lz), "ellipsoid"
(semi-axes lx/2, ly/2, lz/2). "size" stays the enclosing box, so render44.corners / proj_bbox culling stays conservative.
Also inside(mv, p): camera point p (mover frame, z up from the floor) inside or within 1 cm of the mover SOLID (not its box).
Usage: python t59/r59.py SCRIPT.py ARGS...  (patches, then runs SCRIPT as __main__)."""
import os, sys, runpy
import numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/seg44')
import render44 as R
_build0 = R.build


def build(mv):
    shape = mv.get('shape', 'box')
    if shape == 'box': return _build0(mv)
    spec = mujoco.MjSpec.from_file(R.SCENE)
    lx, ly, lz = mv['size']
    b = spec.worldbody.add_body(name='mover', mocap=True, pos=[mv['x'][0], mv['y'][0], 0.0])
    gt = {'cylinder': mujoco.mjtGeom.mjGEOM_CYLINDER, 'ellipsoid': mujoco.mjtGeom.mjGEOM_ELLIPSOID}[shape]
    gs = [lx / 2, lz / 2, 0.0] if shape == 'cylinder' else [lx / 2, ly / 2, lz / 2]
    b.add_geom(name='mover_geom', type=gt, size=gs, pos=[0, 0, lz / 2], contype=0, conaffinity=0, rgba=mv.get('rgba', [0.85, 0.45, 0.15, 1.0]))
    m = spec.compile()
    cid = m.camera('head_camera').id
    fixed = np.zeros(4); mujoco.mju_mulQuat(fixed, m.cam_quat[cid], np.array([0.0, 1.0, 0.0, 0.0])); m.cam_quat[cid] = fixed
    zn = os.environ.get('SEG44_ZNEAR_M')
    if zn: m.vis.map.znear = float(zn) / m.stat.extent
    return m, cid


R.build = build


def inside(mv, u, v, z, tol=0.01):
    lx, ly, lz = mv['size']; shape = mv.get('shape', 'box')
    if shape == 'box': return abs(u) < lx / 2 + tol and abs(v) < ly / 2 + tol and -tol < z < lz + tol
    if shape == 'cylinder': return np.hypot(u, v) < lx / 2 + tol and -tol < z < lz + tol
    a, b, c = lx / 2 + tol, ly / 2 + tol, lz / 2 + tol
    return (u / a) ** 2 + (v / b) ** 2 + ((z - lz / 2) / c) ** 2 < 1.0


if __name__ == '__main__':
    script = sys.argv[1]; sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name='__main__')
