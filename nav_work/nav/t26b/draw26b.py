"""t26b/draw26.py ARM CACHEDIR: original | c3r result | ARM result (green = v19 truth, magenta = raw net mask, red = lock box/dot).
(1) fast-turn false blob removed: net frame with true turn >= 4 deg/fr, c3r (Be7f, t19/cache_real) false-blob px largest while ARM has
    no false blob at that frame -> draw/removed_fastturn_ARM_TAG_fI.jpg
(2) worse: longest run where c3r is on the target (v19 'on') and ARM is not, target visible -> draw/worse_ARM_TAG_fI_nN.jpg
    (also the longest run where ARM locks a wrong object (tracked, not on) and c3r does not -> draw/worse_aw_ARM_TAG_fI_nN.jpg)"""
import sys, os, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth')
from load import load
from truth19 import truth_v19
arm, CD = sys.argv[1:3]; RD = f'{N}/t9/runs'; DD = f'{N}/t26b/draw'; C3 = f'{N}/t19/cache_real'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
def netmask(cd, tag, i):
    for f in sorted(glob.glob(f'{cd}/{tag}.c*.npz')):
        z = np.load(f); ii = [int(z[f'i_{j}']) for j in range(int(z['n']))]
        if ii[0] <= i <= ii[-1] + 1:
            j = max(k for k, x in enumerate(ii) if x <= i) if any(x <= i for x in ii) else 0; sh = tuple(z[f'shape_{j}'])
            return np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)
    return None
def rows(a, tag):
    p = next(p for p in (f'{N}/t26b/out/{tag}.trk_rp_{a}.jsonl', f'{N}/t19/out/{tag}.trk_rp_{a}.jsonl') if os.path.exists(p))
    return [json.loads(l) for l in open(p)]
def panel(bgr, Z, i, cd, r, lab):
    res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]; nm = netmask(cd, tag, i)
    if nm is not None: res[nm] = (0.5 * res[nm] + [127, 0, 127]).astype(np.uint8)
    res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
    if r.get('bb') and r['st'] == 'track': cv2.rectangle(res, tuple(r['bb'][:2]), tuple(r['bb'][2:]), (0, 0, 255), 2)
    if r.get('u') is not None and r['st'] == 'track': cv2.circle(res, (int(r['u']), int(r['v'])), 6, (0, 0, 255), -1)
    cv2.putText(res, lab, (4, 20), 0, 0.45, (255, 255, 255), 1); return res
def draw(tag, i, name, txt):
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, RD)['F']
    bgr = cv2.imread(F['path'][i]); ra, rb = rows('c3r', tag)[i], rows(arm, tag)[i]
    im = np.hstack([bgr, panel(bgr, Z, i, C3, ra, f'c3r f{i} {ra["st"]} {txt}'), panel(bgr, Z, i, CD, rb, f'{arm} f{i} {rb["st"]}')])
    im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA); p = f'{DD}/{name}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print('DRAW', p)
if '--at' in sys.argv:   # T26b: fixed frame (the T26 board case)
    k = sys.argv.index('--at'); tag = sys.argv[k + 1]; draw(sys.argv[k + 1], int(sys.argv[k + 2]), f'case_{arm}_{sys.argv[k + 1]}_f{sys.argv[k + 2]}', 'T26 board case'); sys.exit(0)
best = (0, None, None, 0)
for tag in TAGS:
    a = np.load(f'{N}/t22/res/net_Be7f_{tag}.npz'); b = np.load(f'{N}/t26b/res/net_{arm}_{tag}.npz')
    ib = {int(x): k for k, x in enumerate(b['i'])}
    for k, i in enumerate(a['i']):
        if a['turn'][k] >= 4 and a['nf0'][k] > 0 and int(i) in ib and b['nf0'][ib[int(i)]] == 0 and a['fpx'][k] > best[0]: best = (int(a['fpx'][k]), tag, int(i), float(a['turn'][k]))
if best[1]: draw(best[1], best[2], f'removed_fastturn_{arm}_{best[1]}_f{best[2]}', f'turn {best[3]:.1f}deg/fr falsepx {best[0]}')
for key in ('on', 'aw', 'fast'):
    bw = (0, None, None)
    for tag in TAGS:
        A = np.load(f'{N}/t19/truth/frames_{tag}_rp_c3r_v19.npz'); B = np.load(f'{N}/t26b/sc/frames_{tag}_rp_{arm}_v19.npz')
        n = min(len(A['on']), len(B['on']))
        if key == 'fast':   # T26b: remaining kept loss at a fast turn (true turn >= 2 deg/fr, smoothed over 5 fr)
            Rt = np.load(f'{N}/t19/res/rs_{tag}.npz')['Rt_cv']; tu = np.zeros(n)
            for q in range(1, n): tu[q] = np.degrees(np.arccos(np.clip((np.trace(Rt[q].T @ Rt[q - 1]) - 1) / 2, -1, 1)))
            bad = A['vis'][:n] & A['on'][:n] & ~B['on'][:n] & (np.convolve(tu, np.ones(5) / 5, 'same') >= 2)
        elif key == 'on': bad = A['vis'][:n] & A['on'][:n] & ~B['on'][:n]
        else:
            ta = np.array([r['st'] == 'track' for r in rows('c3r', tag)[:n]]); tb = np.array([r['st'] == 'track' for r in rows(arm, tag)[:n]])
            bad = tb & ~B['on'][:n] & ~(ta & ~A['on'][:n])
        i = 0
        while i < n:
            if bad[i]:
                j = i
                while j < n and bad[j]: j += 1
                if j - i > bw[0]: bw = (j - i, tag, (i + j) // 2)
                i = j
            else: i += 1
    if bw[1]: draw(bw[1], bw[2], f'worse{"" if key == "on" else "_" + key}_{arm}_{bw[1]}_f{bw[2]}_n{bw[0]}', f'run {bw[0]} fr')
