"""t6z/nogo_score.py ZONES.json RUN.jsonl [...]: design 055 T6 no-go zone check with truth (world frame).
Body = trunk centre point; footprint = disk r 0.103 m about it (the body's largest reach, design 054 16.13).
Per run: entries (outside -> inside transitions) and seconds inside, for body and footprint; minimum truth distance
(centre to zone edge; footprint = that - 0.103); believed minimum distance (log nogo.d, house frame, centre);
guard stops / onsets, viewpoints dropped; seconds the mover was inside a zone. Every entry is drawn to
RUN_nogo_entryK.png; the whole run to RUN_nogo.png. --tsv: one tab line per run."""
import sys, json, os
import numpy as np, cv2
FR = 0.103
args = [a for a in sys.argv[1:] if not a.startswith("--")]
tsv = "--tsv" in sys.argv
Z = json.load(open(args[0]))
P = [np.array(z["poly"], np.float32) for z in Z["zones"]]
NM = [z["name"] for z in Z["zones"]]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, drop, r, x0, y0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
def sd(p):  # signed distance (negative inside), per zone
    return [-cv2.pointPolygonTest(q, (float(p[0]), float(p[1])), True) for q in P]
def base():
    H, W = occ.shape
    im = np.full((H, W, 3), 255, np.uint8); im[occ.astype(bool)] = (90, 90, 90); im[drop.astype(bool)] = (200, 0, 200)
    for q in P:
        pts = np.array([[(x - x0) / r, (y - y0) / r] for x, y in q], np.int32)
        ov = im.copy(); cv2.fillPoly(ov, [pts], (0, 200, 255)); im = cv2.addWeighted(ov, 0.4, im, 0.6, 0)
        m = np.zeros(occ.shape, np.uint8); cv2.fillPoly(m, [pts], 1)
        dm = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5) * r
        ring = (dm > 0.29) & (dm < 0.31); im[ring] = (0, 140, 255)
    return im
def px(p): return (int((p[0] - x0) / r), int((p[1] - y0) / r))
if tsv: print("run\tbody_entries\tbody_s\tfoot_entries\tfoot_s\tmin_d\tmin_foot\tmin_belief\tguard_onsets\tguard_frames\tvp_dropped\tmover_in_s")
for jl in args[1:]:
    R = []
    for l in open(jl):
        if not l.startswith("{"): continue
        try: d = json.loads(l)
        except Exception: continue
        if "truth" not in d or "sim_t" not in d: continue
        R.append(d)
    if not R: continue
    t = np.array([d["sim_t"] for d in R]); dt = np.diff(t, append=t[-1])
    D = np.array([sd(d["truth"]) for d in R]); dmin = D.min(1)
    bel = [d["nogo"]["d"] for d in R if isinstance(d.get("nogo"), dict)]
    ng = [d["nogo"] for d in R if isinstance(d.get("nogo"), dict)]
    mov = []
    for d in R:
        f = d.get("follow")
        mw = f.get("mover_w") if isinstance(f, dict) else None
        mov.append(min(sd(mw)) < 0 if mw else False)
    res = {}
    for k, th in [("body", 0.0), ("foot", FR)]:
        ins = dmin < th
        res[k + "_n"] = int(np.sum(ins[1:] & ~ins[:-1]) + ins[0]); res[k + "_s"] = float(np.sum(dt[ins]))
        res[k + "_on"] = [i for i in range(len(ins)) if ins[i] and (i == 0 or not ins[i - 1])]
    name = os.path.basename(jl)[:-6]; out = os.path.dirname(os.path.abspath(jl))
    im = base()
    pts = np.array([px(d["truth"]) for d in R[::3]], np.int32); cv2.polylines(im, [pts], False, (255, 0, 0), 1)
    for d, m in zip(R[::15], mov[::15]):
        f = d.get("follow"); mw = f.get("mover_w") if isinstance(f, dict) else None
        if mw: cv2.circle(im, px(mw), 2, (0, 0, 255) if m else (0, 160, 0), -1)
    k = int(np.argmin(dmin)); cv2.circle(im, px(R[k]["truth"]), 4, (0, 0, 0), 1)
    cv2.imwrite(f"{out}/{name}_nogo.png", cv2.flip(im, 0))
    imgs = [f"{out}/{name}_nogo.png"]
    for j, i in enumerate(sorted(set(res["foot_on"]) | set(res["body_on"]))):
        e = base()
        w = [q for q in range(len(R)) if abs(t[q] - t[i]) <= 15]
        cv2.polylines(e, [np.array([px(R[q]["truth"]) for q in w], np.int32)], False, (255, 0, 0), 1)
        p = R[i]["truth"]; cv2.circle(e, px(p), int(FR / r), (0, 0, 255), 1)
        cv2.line(e, px(p), px([p[0] + 0.2 * np.cos(p[2]), p[1] + 0.2 * np.sin(p[2])]), (0, 0, 255), 1)
        c = px(p); e = cv2.flip(e, 0); cy = e.shape[0] - 1 - c[1]
        e = e[max(0, cy - 150):cy + 150, max(0, c[0] - 150):c[0] + 150]
        e = cv2.resize(e, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        nz = R[i].get("nogo") or {}; nav = R[i].get("nav") or {}
        cv2.putText(e, f"t={t[i]:.1f} d={dmin[i]:.3f} bel={nz.get('d')} kind={nav.get('kind') if isinstance(nav, dict) else ''}", (4, 14), 0, 0.4, (0, 0, 0), 1)
        fn = f"{out}/{name}_nogo_entry{j}.png"; cv2.imwrite(fn, e); imgs.append(fn)
    ms = float(np.sum(dt[np.array(mov)]))
    last = ng[-1]["n"] if ng else [None] * 3
    row = [name, res["body_n"], f"{res['body_s']:.1f}", res["foot_n"], f"{res['foot_s']:.1f}", f"{dmin.min():.3f}", f"{dmin.min() - FR:.3f}", f"{min(bel):.3f}" if bel else "-", last[0], last[1], last[2], f"{ms:.0f}"]
    if tsv: print("\t".join(str(x) for x in row))
    else:
        print(f"== {name}: body entries {res['body_n']} ({res['body_s']:.1f} s), footprint entries {res['foot_n']} ({res['foot_s']:.1f} s), min truth dist centre {dmin.min():.3f} m (footprint {dmin.min() - FR:.3f}) at t={t[k]:.0f} zone {NM[int(np.argmin(D[k]))]}, believed min {row[7]}, guard onsets/frames {last[0]}/{last[1]}, vp dropped {last[2]}, mover inside a zone {ms:.0f} s")
        for p in imgs: print("  image " + p)
