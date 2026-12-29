"""t59/diag59/anaB.py TAG F0 F1: per frame: truth, each object's carried track (area, on truth, spill px outside truth dil 3, carry info),
strict / non-strict bodies (area, on truth, spill), seed vetoes, carry steps (prev area -> snap, warped), W1 / add_gate; IoU of each
object's track between consecutive frames after rotation warp."""
import sys, pickle, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR
tag, F0, F1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
K7 = np.ones((7, 7), np.uint8); out = []
def P(s): print(s); out.append(s)
def bb(m):
    ys, xs = np.nonzero(m); return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None
for f in range(F0, F1 + 1):
    tm = LK.truth_half(S0, Z, f, R4); td = cv2.dilate(tm.astype(np.uint8), K7) > 0
    P(f'--- f{f} speed {R["tspeed"][f]:.2f} truth {int(tm.sum())} bbox {bb(tm)}')
    for oi, o in R['res'].items():
        if f in o['track']:
            m = o['track'][f]; P(f'   obj {oi} [{o["start"]}-{o["end"]}] {"OUT" if o["start"] <= f <= o["end"] else "not output"} track {int(m.sum())} on truth {int((m & td).sum())} spill {int((m & ~td).sum())} bbox {bb(m)} info {o["info"].get(f)}')
    for bi, b in enumerate(R['bodies'].get(f, [])):
        P(f'   body {bi} {b["kind"]} area {b["area"]} on truth {int((b["body"] & td).sum())} spill {int((b["body"] & ~td).sum())} bbox {bb(b["body"])} strict {b["strict"]} ok {b["ok"]} contra {b.get("contra")} tests {b["tests"]} why {b["m50why"]}')
    for bt in R['btest']:
        if bt['f'] == f and bt['fn'] == 'run': P(f'   seed body_test area {bt["area"]} moving {bt["mv"]} {bt["info"]}')
    for c in R['carry']:
        if c['g'] == f: P(f'   carry {c["f"]}->{f} prev {c["a_prev"]} snap {c["a_snap"]} warped {c["a_wm"]} {c["info"]}' + (f' snap on truth {int((c["snap"] & td).sum())} spill {int((c["snap"] & ~td).sum())}' if c['snap'] is not None else ''))
    for w in R['w1']:
        if w['f'] == f: P(f'   W1 call a_in {w["a_in"]} nr {w["nr"]} {w["log"]}')
    for a in R['addg']:
        if a['f'] == f and a['nr']: P(f'   add_gate {a}')
open(f'{DG}/out/{tag}_tableB.txt', 'w').write('\n'.join(out) + '\n')
