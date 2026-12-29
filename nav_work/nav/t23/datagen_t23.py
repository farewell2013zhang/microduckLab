"""t23/datagen_t23.py OUT_DIR SEED [SEED ...]: design 055 T23 - vision-sim datagen.make (unchanged file) + for the T23 persistence labels:
- more stop-and-go / decelerating movers (sim only): with p .65 a mover's path is a closed polyline driven by a speed profile:
  'stopgo2' (35 %): cruise 0.3-3 s, instant stop held 0.5-5 s, go again;  'decel' (30 %): cruise, decelerate over 0.3-2 s to 0
  (60 %) or to a creep of 0.003-0.02 m/s, hold 0.5-5 s, accelerate over 0.3-1.5 s; else the original datagen._path kinds.
  Holds: 70 % 0.5-5 s, 30 % 5-9 s (so the fade after 3 s is seen). 25 % of new paths start still for 1-4 s (never moved = not a target).
- per frame: 'inst' (half size uint8: 0 none, 1 target, 2 rival pixels where the half-size class is 1), 'mpos' (2, 3) mover centres
  (nan when absent), 'walker' (2,) deforming movers (deforming = motion). Movers keep class 1 at every frame (no T13c still class);
  the trainer turns stopped movers into soft targets from mpos (t23/train_t23.py).
Seeds: use fresh ones (gen 3600-3999, hard 2600-2999). Writes OUT_DIR/s<seed>.npz (no preview)."""
import sys, inspect, re
from pathlib import Path
import numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import datagen as DG
import realistic_worlds as RW

_orig_path = DG._path


def _profile_path(rng, kind):
    speed = float(rng.uniform(0.1, 0.8))
    c = np.array([rng.uniform(0.7, 2.2), rng.uniform(-0.8, 0.8)])
    n = int(rng.integers(3, 6))
    pts = c + rng.uniform(-0.8, 0.8, (n, 2)); pts = np.vstack([pts, pts[:1]])
    seg = np.maximum(np.linalg.norm(np.diff(pts, axis=0), axis=1), 1e-3); cum = np.r_[0, np.cumsum(seg)]; per = cum[-1]
    dt = 1 / 300.0; T = np.arange(0, 14.0, dt); v = np.zeros_like(T)
    t, cur = 0.0, speed
    def put(t0, t1, va, vb):
        i0, i1 = int(t0 / dt), min(int(t1 / dt), len(T))
        if i1 > i0: v[i0:i1] = np.linspace(va, vb, i1 - i0, endpoint=False)
    first = True
    if rng.random() < 0.25:   # never moved yet: still 1-4 s at the start (not a target until it moves)
        d = float(rng.uniform(1.0, 4.0)); put(0.0, d, 0.0, 0.0); t = d
    while t < 14.0:
        d = float(rng.uniform(0.3, 3.0) if first else rng.uniform(0.5, 3.0)); put(t, t + d, cur, cur); t += d; first = False
        if kind == 'stopgo2':
            low, dd = 0.0, 0.0
        else:
            low = 0.0 if rng.random() < 0.6 else float(rng.uniform(0.003, 0.02)); dd = float(rng.uniform(0.3, 2.0))
        put(t, t + dd, cur, low); t += dd
        hold = float(rng.uniform(0.5, 5.0) if rng.random() < 0.7 else rng.uniform(5.0, 9.0)); put(t, t + hold, low, low); t += hold
        nxt = float(rng.uniform(0.1, 0.8))
        da = 0.0 if kind == 'stopgo2' else float(rng.uniform(0.3, 1.5)); put(t, t + da, low, nxt); t += da; cur = nxt
    s = np.r_[0, np.cumsum(v[:-1]) * dt]

    def f(tt):
        si = float(np.interp(tt, T, s)) % per
        k = min(int(np.searchsorted(cum, si, side='right')) - 1, len(seg) - 1)
        return pts[k] + (pts[k + 1] - pts[k]) * (si - cum[k]) / seg[k]
    return f


def _path_t23(rng, start_far=True):
    r = rng.random()
    if r < 0.35: return _orig_path(rng, start_far)
    return _profile_path(rng, 'stopgo2' if r < 0.70 else 'decel')


DG._path = _path_t23
src = inspect.getsource(DG.make)
REP = [
    ('"trunk_xy", "head_q")}', '"trunk_xy", "head_q", "inst", "mpos")}'),
    ('                cls[is_geom & (gid == geoms[name])] = 3 if name in still_mv else 1\n',
     '                cls[is_geom & (gid == geoms[name])] = 3 if name in still_mv else 1\n                _inst[is_geom & (gid == geoms[name])] = 1 if name == "target" else 2\n'),
    ('        still_mv = set()\n', '        still_mv = set()\n        _inst = np.zeros(gid.shape, np.uint8)\n'),
    ('                     ("head_q", [data.qpos[a] for a in head.qadr])):',
     '                     ("head_q", [data.qpos[a] for a in head.qadr]), ("inst", _inst_half(_inst, _half_label(label))), ("mpos", _mpos(model, data, target, rival))):'),
    ('np.savez_compressed(out / f"s{seed}.npz", K_full=head.K, K_half=K_half, info=np.array(repr(info)), **arrays)',
     'np.savez_compressed(out / f"s{seed}.npz", K_full=head.K, K_half=K_half, info=np.array(repr(info)), fps=np.array(fps), walker=np.array([bool(m is not None and m["walker"]) for m in (target, rival)]), **arrays)'),
]
for a, b in REP:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
src = src.replace('def make(', 'def make_t23(')


def _inst_half(inst, half_lab):
    h, w = inst.shape
    b = inst[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4)
    o = np.where((b == 1).sum(-1) >= (b == 2).sum(-1), 1, 2).astype(np.uint8)
    o[(b == 0).all(-1)] = 0
    o[(half_lab & 7) != 1] = 0
    return o


def _mpos(model, data, target, rival):
    import mujoco
    out = np.full((2, 3), np.nan)
    for j, (name, mv) in enumerate((("target", target), ("rival", rival))):
        if mv is not None:
            out[j] = data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]]
    return out


G = DG.__dict__.copy(); G.update(_inst_half=_inst_half, _mpos=_mpos, np=np)
exec(compile(src, 'datagen_t23_make', 'exec'), G)
make_t23 = G['make_t23']

if __name__ == '__main__':
    import shutil, time
    out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
    for s in map(int, sys.argv[2:]):
        if (out / f's{s}.npz').exists(): continue
        t0 = time.time(); make_t23(s, out); shutil.rmtree(out / 'tex' / f's{s}', ignore_errors=True)
        print('scene', s, round(time.time() - t0, 1), 's', flush=True)
