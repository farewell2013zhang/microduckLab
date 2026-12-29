"""t59/diag59/fillB.py TAG F...: zone-level view of the seed fills and W1 decisions: for each fill_body50 call whose body spills
(> 20 px outside truth dil 3): zone list (zone, area, with-px, against-px, joined) with each zone's px outside truth; W1 dbg lines;
carry steps into the frame; add_gate."""
import sys, pickle, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR
tag = sys.argv[1]; FS = [int(x) for x in sys.argv[2:]]
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
for f in FS:
    tm = LK.truth_half(S0, Z, f, R4); td = cv2.dilate(tm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; lab = R['lab'].get(f)
    print(f'=== f{f}')
    for fi in R['fill'].get(f, []):
        if fi['body'] is None or (fi['body'] & ~td).sum() < 20: continue
        zs = [(z, a, nw, na, ok, int(((lab == z) & ~td).sum()), int(((lab == z) & td).sum())) for (z, a, nw, na, ok) in fi['info']]
        print(f'   fill body {int(fi["body"].sum())} spill {int((fi["body"] & ~td).sum())}; zones (z, area, with, against, joined, px off-truth, px on-truth): {zs}')
    seen = set()
    for w in R['w1']:
        if w['f'] == f and tuple(w['log']) not in seen: seen.add(tuple(w['log'])); print(f'   W1 a_in {w["a_in"]} nr {w["nr"]}: {w["log"]}')
    seen = set()
    for c in R['carry']:
        if c['g'] == f and (c['f'], c['a_prev']) not in seen:
            seen.add((c['f'], c['a_prev'])); print(f'   carry {c["f"]}->{f} prev {c["a_prev"]} snap {c["a_snap"]} warped {c["a_wm"]} shift {np.round(c["info"]["shift"], 1).tolist()} scale {c["info"]["scale"]:.3f}' + (f' | snap on truth {int((c["snap"] & td).sum())} off {int((c["snap"] & ~td).sum())}; warped on truth {int((c["wm"] & td).sum())} off {int((c["wm"] & ~td).sum())}' if c['snap'] is not None else ''))
