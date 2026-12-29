"""t6z/draw_event.py ZONES RUN.jsonl T LABEL: truth map + zones (+0.3 m ring) + truth path t-15..t+5 s, robot at T (disk r 0.103) -> RUN_LABEL.png"""
import sys, json, numpy as np, cv2
sys.argv, (Zf, jl, T0, lab) = sys.argv[:1] + [sys.argv[1]], sys.argv[1:5]
import importlib.util
spec = importlib.util.spec_from_file_location("ns", "/Users/samsung-pc/MicroduckLab/nav_work/nav/t6z/nogo_score.py")
T0 = float(T0); R = [json.loads(l) for l in open(jl) if l.startswith('{"d_odom')]
ns = importlib.util.module_from_spec(spec); sys.argv = ["x", Zf]; spec.loader.exec_module(ns)
e = ns.base(); w = [d for d in R if T0 - 15 <= d["t"] <= T0 + 5]
cv2.polylines(e, [np.array([ns.px(d["truth"]) for d in w], np.int32)], False, (255, 0, 0), 1)
d = min(R, key=lambda d: abs(d["t"] - T0)); p = d["truth"]
cv2.circle(e, ns.px(p), int(0.103 / ns.r), (0, 0, 255), 1); cv2.line(e, ns.px(p), ns.px([p[0] + 0.2 * np.cos(p[2]), p[1] + 0.2 * np.sin(p[2])]), (0, 0, 255), 1)
c = ns.px(p); e = cv2.flip(e, 0); cy = e.shape[0] - 1 - c[1]
e = cv2.resize(e[max(0, cy - 120):cy + 120, max(0, c[0] - 120):c[0] + 120], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
nz = d.get("nogo") or {}
cv2.putText(e, f"{lab} t={d['sim_t']:.1f} mode={d.get('mode')} kind={(d.get('nav') or {}).get('kind')} nogo d={nz.get('d')} truth d={min(ns.sd(p)):.2f}", (4, 14), 0, 0.45, (0, 0, 0), 1)
fn = jl[:-6] + f"_{lab}.png"; cv2.imwrite(fn, e); print(fn)
