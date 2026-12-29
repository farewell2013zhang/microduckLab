"""t13c/patch_bs.py: adds optional mover keys to body_server.py (absent = exactly as before): "light" {scale, head, ambient,
dir, tint} for training-data lighting variety; "v_range", "stop_p", "stop_s" for the leash legs (defaults 0.3-1.2, 0.5, 2-15)."""
import py_compile, shutil, os
P = '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/sim/body_server.py'
s = open(P).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep("""                          pos=[0.0, 0.0, lz / 2], contype=0, conaffinity=0, rgba=mover.get("rgba", [0.85, 0.45, 0.15, 1.0]))
""", """                          pos=[0.0, 0.0, lz / 2], contype=0, conaffinity=0, rgba=mover.get("rgba", [0.85, 0.45, 0.15, 1.0]))
        # design 055 T13c (training recordings only; key absent = unchanged): "light" {"scale", "head", "ambient", "dir",
        # "tint"} scales / tints the scene lights and the headlight, "dir" turns the directional light
        lt = mover.get("light")
        if lt:
            tint = np.asarray(lt.get("tint", [1.0, 1.0, 1.0]), dtype=float)
            for light in spec.lights:
                light.diffuse = np.asarray(light.diffuse, dtype=float) * float(lt.get("scale", 1.0)) * tint
                if "dir" in lt:
                    light.dir = np.asarray(lt["dir"], dtype=float)
            hl = spec.visual.headlight
            hl.diffuse = np.asarray(hl.diffuse, dtype=float) * float(lt.get("head", 1.0)) * tint
            hl.ambient = np.asarray(hl.ambient, dtype=float) * float(lt.get("ambient", 1.0)) * tint
""")
rep("                    v = rng.uniform(0.3, 1.2)\n", "                    v = rng.uniform(*self.mover.get(\"v_range\", (0.3, 1.2)))\n")
rep("""                    if rng.random() < 0.5:
                        t += rng.uniform(2, 15)""", """                    if rng.random() < float(self.mover.get("stop_p", 0.5)):
                        t += rng.uniform(*self.mover.get("stop_s", (2, 15)))""")
tmp = P + '.t13c_tmp.py'; open(tmp, 'w').write(s); py_compile.compile(tmp, doraise=True); os.replace(tmp, P); print('patched')
