"""t13c/patch_dg.py: datagen.py seeds 6000-6199 (T13C_FROM) = the twin's failure modes from the generator (no twin pixels):
plain solid-colour boxes of any hue / size, still targets (labelled still = class 3 once stopped >= 0.6 s), tables with thin
legs, hard shadows, glossy floors, plain walls. Other seeds unchanged (own rng [seed, 131])."""
import py_compile, os
P = '/Users/samsung-pc/MicroduckLab/vision-sim/datagen.py'
s = open(P).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:70], s.count(a)); s = s.replace(a, b)
rep("import cv2\n", "import colorsys\n\nimport cv2\n")
rep("T7F_FROM = 4000  #", "T13C_FROM = 6000  # design 055 T13c: 6000-6199 twin failure modes (plain coloured boxes, still targets, legs, shadows, gloss)\nT7F_FROM = 4000  #")
rep("""    if photo:  # TEST ONLY: photographic movers in 70 % (fabric / item photos), plain in 30 %
""", """    t13c = T13C_FROM <= seed < T13C_FROM + 200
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
""")
rep("""    gloss = None
    if t7t:  # T7t:""", """    gloss = None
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
            sx, sy, sz = clu(0.05, 0.4), clu(0.05, 0.4), clu(0.05, 0.4)
            for _try in range(40):
                p = np.array([crng.uniform(0.4, 3.5), crng.uniform(-2.0, 2.0)])
                if np.linalg.norm(swept - p, axis=1).min() > np.hypot(sx, sy) + 0.1 and np.hypot(*p) > np.hypot(sx, sy) + 0.3:
                    break
            else:
                continue
            items.append((GEOM.mjGEOM_BOX, [float(p[0]), float(p[1]), float(sz)], [float(sx), float(sy), float(sz)],
                          [float(x) for x in colorsys.hsv_to_rgb(crng.uniform(0, 1), crng.uniform(0.2, 1.0), crng.uniform(0.2, 0.95))] + [1.0]))
        lights.update(shadows=True, softness=float(crng.uniform(0.0, 0.3)), tint_win=[1.0, 1.0, 1.0], tint_lamp=[1.0, 1.0, 1.0],
                      sun=(dict(dir=[float(crng.uniform(-0.5, 0.5)), float(crng.uniform(-1, 1)), float(-crng.uniform(0.3, 1.0))], v=float(crng.uniform(0.2, 0.7)))
                           if crng.random() < 0.5 else None))
    if t7t:  # T7t:""")
rep("""    if t7t:
        info["t7t"] = dict(""", """    if t13c:
        info["t13c"] = True
    if t7t:
        info["t7t"] = dict(""")
rep("""        for name, mv in (("target", target), ("rival", rival)):
            if mv is not None:
                cls[is_geom & (gid == geoms[name])] = 1
""", """        still_mv = set()
        for name, mv in (("target", target), ("rival", rival)):
            if mv is not None:
                # T13c: a mover stopped for >= 0.6 s is a still thing (class 3); its shadow is then not moving light
                if info.get("t13c") and t >= 0.6 and all(np.linalg.norm(np.asarray(mv["path"](t - 0.05 * k)) - np.asarray(mv["path"](t - 0.05 * (k + 1)))) < 0.001 for k in range(12)):
                    still_mv.add(name)
                cls[is_geom & (gid == geoms[name])] = 3 if name in still_mv else 1
""")
rep("""        data.mocap_pos[:] = [0.0, 0.0, -50.0]
""", """        if still_mv:  # T13c: only the moving movers are taken away
            for name in ("target", "rival"):
                if name not in still_mv:
                    data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]] = [0.0, 0.0, -50.0]
        else:
            data.mocap_pos[:] = [0.0, 0.0, -50.0]
""")
rep("""        light = (np.abs(with_movers - without).max(-1) > LIGHT_DIFF) & ((cls & 7) != 1)
""", """        light = (np.abs(with_movers - without).max(-1) > LIGHT_DIFF) & ((cls & 7) != 1)
        if still_mv:
            light &= ~np.isin(gid, [geoms[n] for n in still_mv]) | ~is_geom
""")
tmp = P + '.t13c_tmp.py'; open(tmp, 'w').write(s); py_compile.compile(tmp, doraise=True); os.replace(tmp, P); print('patched')
