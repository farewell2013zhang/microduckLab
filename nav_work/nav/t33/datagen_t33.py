"""t33/datagen_t33.py OUT SEEDS...: design 055 T33 training scenes (seeds 7000-7059), a wrapper around vision-sim/datagen.py
(unchanged). Seeds 7000-7059 are 'gen' seeds of datagen (T7n mix: lens, fps, lighting, camouflage); on top of that:

1. Long STILL-CAMERA stretches: the trunk plan has stand segments of 4-12 s (optionally 0.5-2.5 s of walking / turning
   before, moving segments of 1-3 s between); during a stand (from t = 1 s: the head first finds the target) the head is held where it was (50 %) or pans slowly
   (0.05-0.3 deg/frame, yaw; stops at the joint limit) - the follower and the random look-around are switched off; half of
   the stands have a small standing sway (bob 0.5-1.5 mm, roll 0.2-0.8 deg, pitch 0.1-0.5 deg, 0.3-1.0 Hz).
2. 4-8 NEVER-MOVING look-alikes: mover shapes (sphere / box / ellipsoid / capsule / cylinder, mover sizes 3-25 cm) in a
   mover's own colour (x 0.85-1.15) or its texture, or a plain saturated colour (s 0.6-1, v 0.35-1); placed 0.5-3.0 m ahead,
   clear of the movers' swept path. They are world geoms -> datagen labels them 3 (still thing).
3. The movers keep datagen's convention: a paused mover (stopgo pauses 0.5-2 s) is labelled 1 (moving).
info['t33'] records the plan and the look-alikes. Own rngs ([seed, 330..334]); datagen's own draws are unchanged apart
from the trunk plan (the gen plan is not drawn).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, str(VS))
import colorsys
import mujoco
import datagen as DG
import track_sim as T

GEOM = mujoco.mjtGeom
STATE = dict(seed=None, plan=None, movers=[], t=0.0, head=None, hold=None, looks=[])


# ---------------------------------------------------------------- the trunk plan with long stands
def plan_t33(seed):
    r = np.random.default_rng([seed, 330])
    segs, t = [], 0.0
    if r.random() < 0.5:
        d = float(r.uniform(0.5, 2.5)); segs.append(dict(t0=t, t1=t + d, vx=float(r.uniform(-0.15, 0.3)), w=float(r.uniform(-1.2, 1.2)), stand=False)); t += d
    while t < T.DURATION + 1:
        d = float(r.uniform(4.0, 12.0))
        pan = 0.0 if r.random() < 0.5 else float(r.uniform(0.05, 0.3) * r.choice([-1, 1]))   # deg / frame
        sway = dict(bob=float(r.uniform(0.0005, 0.0015)), roll=float(np.radians(r.uniform(0.2, 0.8))), pitch=float(np.radians(r.uniform(0.1, 0.5))),
                    f=float(r.uniform(0.3, 1.0)), ph=float(r.uniform(0, 2 * np.pi))) if r.random() < 0.5 else None
        segs.append(dict(t0=t, t1=t + d, vx=0.0, w=0.0, stand=True, pan=pan, sway=sway)); t += d
        d = float(r.uniform(1.0, 3.0))
        mode = r.choice(['walk', 'turn', 'both'])
        segs.append(dict(t0=t, t1=t + d, vx=float(r.uniform(-0.15, 0.3)) if mode != 'turn' else 0.0,
                         w=float(r.uniform(-1.2, 1.2)) if mode != 'walk' else 0.0, stand=False)); t += d
    gait = dict(f=float(r.uniform(1.5, 3.0)), bob=float(r.uniform(0.002, 0.012)), roll=np.radians(r.uniform(0.5, 4.0)), pitch=np.radians(r.uniform(0.3, 3.0)))
    return segs, gait


def _plan_gen(rng):   # replaces datagen.trunk_plan_gen (make() calls it with its rng; the plan is the T33 one)
    segs, gait = STATE['plan']
    return [(s['t0'], s['t1'], s['vx'], s['w']) for s in segs], gait


class Trunk33(DG.Trunk):
    def at(self, t):
        super().at(t)
        STATE['t'] = t
        seg = next((s for s in STATE['plan'][0] if s['t0'] <= t < s['t1']), None)
        if seg is None or not seg['stand'] or t < 1.0:   # the first second: the head finds the target first
            STATE['hold'] = None
            return
        h = STATE['head']
        if STATE['hold'] is None or STATE['hold'][0] is not seg:
            q0 = np.array(h._tgt, float).copy() if h is not None else None
            STATE['hold'] = (seg, q0, t)
        sw = seg['sway']
        if sw:
            a = 2 * np.pi * sw['f'] * t + sw['ph']
            quat = np.zeros(4)
            mujoco.mju_euler2Quat(quat, np.array([sw['roll'] * np.sin(a), sw['pitch'] * np.sin(1.3 * a + 0.7), self.yaw0 + self.yaw]), 'xyz')
            self.d.qpos[2] = self.x0[2] + sw['bob'] * np.sin(2 * a)
            self.d.qpos[3:7] = quat


class Head33(T.Head):
    """target is held (or panned slowly) during a stand; the follower's / look-around's writes are ignored then."""
    def __init__(self, model, data):
        self._tgt = None
        super().__init__(model, data)
        STATE['head'] = self

    @property
    def target(self):
        hd = STATE['hold']
        if hd is None or hd[1] is None:
            return self._tgt
        seg, q0, t0 = hd
        q = q0.copy()
        q[1] = np.clip(q0[1] + np.radians(seg['pan']) * STATE['fps'] * (STATE['t'] - t0), -T.YAW_LIMIT, T.YAW_LIMIT)
        return q

    @target.setter
    def target(self, v):
        if STATE['hold'] is None:
            self._tgt = np.array(v, float)


# ---------------------------------------------------------------- the never-moving look-alikes
_mover_gen0 = DG._mover_gen


def _mover_capture(rng, files, target_rgb=None):
    m = _mover_gen0(rng, files, target_rgb)
    STATE['movers'].append(m)
    return m


def lookalikes(seed, movers):
    r = np.random.default_rng([seed, 331])
    ts = np.arange(0, T.DURATION + 1e-6, 0.1)
    swept = np.array([m['path'](t) for m in movers for t in ts])
    lu = lambda lo, hi: float(np.exp(r.uniform(np.log(lo), np.log(hi))))
    out = []
    for _ in range(int(r.integers(4, 9))):
        kind = DG.KINDS[int(r.integers(len(DG.KINDS)))]
        a = lu(0.03, 0.25)
        size = {GEOM.mjGEOM_SPHERE: [a, 0, 0], GEOM.mjGEOM_BOX: [lu(0.03, 0.3), lu(0.03, 0.3), lu(0.03, 0.25)],
                GEOM.mjGEOM_ELLIPSOID: [lu(0.03, 0.3), lu(0.03, 0.3), lu(0.03, 0.25)],
                GEOM.mjGEOM_CAPSULE: [a * 0.6, lu(0.02, 0.2), 0], GEOM.mjGEOM_CYLINDER: [a, lu(0.02, 0.25), 0]}[kind]
        z = {GEOM.mjGEOM_SPHERE: size[0], GEOM.mjGEOM_BOX: size[2], GEOM.mjGEOM_ELLIPSOID: size[2], GEOM.mjGEOM_CAPSULE: size[0] + size[1], GEOM.mjGEOM_CYLINDER: size[1]}[kind]
        reach = np.hypot(size[0], max(size[1], size[0])) + 0.12
        for _try in range(60):
            p = np.array([r.uniform(0.5, 3.0), r.uniform(-1.6, 1.6)])
            if np.linalg.norm(swept - p, axis=1).min() > reach and np.hypot(*p) > reach + 0.3:
                break
        else:
            continue
        m = movers[int(r.integers(len(movers)))]
        u = r.random()
        if u < 0.5 and m['look'] is not None and r.random() < 0.5:
            look = ('mat', f"mat_{m['look']}")              # the mover's own texture (material made by datagen's edit)
        elif u < 0.5:
            look = ('rgba', [float(x) for x in np.clip(np.array(m['rgba'][:3]) * r.uniform(0.85, 1.15, 3), 0, 1)] + [1.0])
        else:
            look = ('rgba', [float(x) for x in colorsys.hsv_to_rgb(r.uniform(0, 1), r.uniform(0.6, 1.0), r.uniform(0.35, 1.0))] + [1.0])
        out.append(dict(kind=int(kind), pos=[float(p[0]), float(p[1]), float(z)], size=[float(x) for x in size], look=look))
    return out


class _SpecProxy:
    @staticmethod
    def from_file(path):
        spec = mujoco.MjSpec.from_file(path)
        looks = STATE['looks'] = lookalikes(STATE['seed'], STATE['movers'])
        for i, g in enumerate(looks):
            kw = dict(name=f't33_look{i}', type=g['kind'], pos=g['pos'], size=g['size'], contype=0, conaffinity=0)
            if g['look'][0] == 'mat':
                kw['material'] = g['look'][1]
            else:
                kw['rgba'] = g['look'][1]
            spec.worldbody.add_geom(**kw)
        return spec


class _MjProxy:
    MjSpec = _SpecProxy

    def __getattr__(self, k):
        return getattr(mujoco, k)


_scene0 = DG.scene


def _scene(seed, tex_root):
    STATE.update(seed=seed, movers=[], hold=None, looks=[], plan=plan_t33(seed))
    model, geoms, target, rival, info, rng = _scene0(seed, tex_root)
    STATE['fps'] = info.get('fps', DG.FPS)
    info['t33'] = dict(plan=[{k: v for k, v in s.items()} for s in STATE['plan'][0]], looks=STATE['looks'])
    return model, geoms, target, rival, info, rng


DG.scene, DG._mover_gen, DG.trunk_plan_gen, DG.Trunk, DG.mujoco = _scene, _mover_capture, _plan_gen, Trunk33, _MjProxy()
DG.T.Head = Head33

if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
    for a in sys.argv[2:]:
        seed = int(a)
        assert 7000 <= seed < 7100 and DG.is_gen(seed)
        arrays, info = DG.make(seed, out)
        print(seed, info, flush=True)
        print(DG.preview(arrays, out / f's{seed}_preview.png'), flush=True)
