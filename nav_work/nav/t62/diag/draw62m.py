"""t62/diag/draw62m.py OUTDIR NPER [FINALSPEC]: representative missed frames per miss category (cats62), original | result (draw61d panel:
title above with category, set / tag / frame, properties and the stage that lost it; legend below; magenta = detected, green = truth).
Examples are spread evenly over each category's sorted list (deterministic). Env STAGE (stage62 json), PFWHY (pfwhy62 json)."""
import sys, os, json, glob, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t62'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D, f'{D}/diag'): sys.path.insert(0, p)
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK
import common61b as CB, draw61d as DR
from cats62 import CATS, prim
outd, nper = sys.argv[1], int(sys.argv[2]); os.makedirs(outd, exist_ok=True)
FIN = dict(tw=f'{D}/out/dev/base/tw/main1/C12_S3+S4', dP=f'{D}/out/dev/base/dP/main1/C12_S3+S4', dY=f'{D}/out/dev/base/dY/main1/C12_S3+S4', simdev=f'{N}/t61e/out/final/sim/main1/C12_S3+S4')
ST = dict(tw='fresh59', simdev='sim', dP='dP', dY='dY')
rows = [r for s in ('tw', 'dP', 'dY', 'simdev') for r in json.load(open(f'{D}/diag/rows_{s}.json'))]
STG = json.load(open(os.environ['STAGE'])) if os.environ.get('STAGE') else {}
PW = {(p['set'], p['tag'], p['f'], p['k']): p['why'] for p in json.load(open(os.environ['PFWHY']))} if os.environ.get('PFWHY') else {}
def stage(r):
    if r['raw']: return 'post-filter/combo: ' + '; '.join(PW.get((r['set'], r['tag'], r['f'], r['k']), r['raw']))
    return 'detector: ' + STG.get(f"{r['set']}|{r['tag']}|{r['f']}|{r['k']}", '?')
def truth(r):
    tag, f = r['tag'], r['f']
    if r['set'] == 'dY':
        cl = cv2.imread(f'{N}/t60/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
        return cv2.resize((cl == 10 + r['k']).astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    if r['set'] == 'dP': import truth58 as TR
    else: import truth59 as TR
    S = TR.seg(tag); return LK.truth_half(S, dict(npx=S['npx']), f, R4)
def regs(r):
    for fn in glob.glob(f"{FIN[r['set']]}/{r['tag']}_*.pkl"):
        A = pickle.load(open(fn, 'rb'))
        if A['a'] <= r['f'] <= A['b']: return [np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool) for _, p in A['frames'].get(r['f'], [])]
    return []
mis = [r for r in rows if not r['hit']]; paths = []
for ci, (n, _) in enumerate(CATS):
    L = sorted([r for r in mis if prim(r) == n], key=lambda r: (r['set'], r['tag'], r['f']))
    if not L: continue
    pick = [L[int(i)] for i in np.linspace(0, len(L) - 1, min(nper, len(L)))]
    for r in pick:
        clip = CB.clip_of(ST[r['set']], r['tag']); img = clip.img(r['f'])
        fmt = lambda v: '-' if v is None else f'{v:.1f}'
        l1 = f"MISS [{n}] {r['set']} {r['tag']} f{r['f']}" + (f" animal {r['k']}" if r['set'] == 'dY' else '')
        l2 = f"size {r['size']} px, comp {fmt(r['vimg'])} / raw {fmt(r['vraw'])} px/f"; l2b = f"cam {fmt(r['crot'])} deg/f {fmt(r['ctr'])} cm/f, dE {fmt(r['dE'])}, border {int(r['border'])} partial {int(r['partial'])}"
        l3 = 'lost at ' + stage(r)
        pan = DR.panel(img, regs(r), truth(r), [l1, l2, l2b, l3[:60], l3[60:120]])
        fn = f"{outd}/c{ci}_{r['set']}_{r['tag']}_{r['f']}_{r['k']}.jpg"; cv2.imwrite(fn, pan, [cv2.IMWRITE_JPEG_QUALITY, 80]); paths.append(fn)
print(len(paths), 'drawings in', outd)
