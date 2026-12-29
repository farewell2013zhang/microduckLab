"""t45b/births45b_run.py SET P_SET: apply the T45b look test (windows 0.5 / 1.0 s from the birth, candidate = lock mask at the birth,
followed), E4 (fixate42 replica, birth..birth+3) and R4 (rel43b REL_SET, birth..birth+3) to the STANDING c3m3 births of
out/births_SET.json (births45b.py). Twin: frames t9/runs, SENSOR pose t19/res/rs_TAG.npz (Rr_cv, Cr + AR(1) 0.7 mm noise as grow45b),
ToF tofz (tof_world). Sim: step-S sensor chain (births45b.sim_pose), floor normal / height of the frame, no ToF.
Out out/bv45b_SET.json {key: {G5: {look, tile, comb}, G10: {...}, E4, R4, dep (foot depth m), ms}}. Prints counts only."""
import sys, os, json, numpy as np, cv2
from collections import deque, defaultdict
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t45b', 't31', 't34'): sys.path.insert(0, f'{N}/{p}')
os.environ.setdefault('T31_TEX', f'{N}/t34/tex')
import grow45b as B, test45b as TB
SET = sys.argv[1]; PS = B.pset(sys.argv[2] if len(sys.argv) > 2 else ''); PP = dict(B.P_DEF); PP.update(PS)
BL = json.load(open(f'{N}/t45b/out/births_{SET}.json'))
todo = defaultdict(list)
for b in BL:
    if b['standing'] and b['mask_idx'] is not None and b['label'] in ('right', 'wrong'): todo[b['seq']].append(b)
OUTD = {}; nfail = 0
LIMIT = int(os.environ.get('LIMIT', '0'))
if LIMIT: todo = dict(list(todo.items())[:LIMIT])


def run_birth(b, frs, masks, K):
    j0 = next((n for n, f in enumerate(frs) if f['k'] == b['mask_frame']), None)
    if j0 is None: return None
    zone = masks[b['mask_frame']]
    r = TB.new45b(frs, j0, zone, K, PP, PS)
    out = {w: {x: r[w][x] for x in ('look', 'tile', 'comb')} for w in r}
    out['ms'] = r['G10']['ms']
    out['E4'] = TB.e4(frs, j0 + 3, masks, zone, K) if j0 + 3 < len(frs) else 'none'
    out['R4'] = TB.r4(frs, j0, min(j0 + 3, len(frs) - 1), masks, zone, K)
    f0 = frs[j0]; d = TB.foot_depth(K, zone, f0['nr'], f0['h']); out['dep'] = d
    return out


if SET.startswith('twin'):
    K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
    for tag, bs in todo.items():
        rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); R, t = rs['Rr_cv'], rs['sim_t']; C = B.emul_C(rs['Cr'], t, 4545 + int(tag.split('_s')[-1]))
        try: TW = B.tof_world(tag, f'{N}/t9/runs')
        except Exception as e: TW = None; print(tag, 'no ToF', repr(e)[:80])
        z = np.load(bs[0]['mask_path']); MK = dict(zip(z['i'].tolist(), z['m'])); fd = os.path.dirname(bs[0]['frame'])
        for b in bs:
            m0 = b['mask_frame']; ks = [k for k in range(max(1, m0 - 8), len(t)) if t[k] - t[m0] <= 1.0 + 1e-6]
            frs = []
            for k in ks:
                img = cv2.imread(f'{fd}/{k:06d}.jpg')
                if img is None: break
                nr = R[k].T @ np.array([0, 0, -1.0])
                frs.append(dict(k=k, t=float(t[k]), rgb=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), R=R[k], C=C[k], nr=nr, h=float(C[k][2]), fl=None,
                                cells=B.tof_cells(TW, float(t[k]), R[k], C[k], K), gap=False))
            masks = {k: TB.unpack(MK[k]) for k in ks if k in MK}
            r = run_birth(b, frs, masks, K)
            if r is None: nfail += 1
            else: OUTD[b['key']] = r
        print(SET, tag, len(OUTD), flush=True)
else:
    import sim31, sim34, births45b as BB  # noqa
    dom = SET[4:]
    for q in sim31.seqs(dom):
        key = q.replace('/', '__'); bs = todo.get(q) or todo.get(key) or todo.get(key + '_S')
        if not bs: continue
        R, C, t, fps = BB.sim_pose(q); K = np.asarray(sim31.K(q), float)
        z = np.load(bs[0]['mask_path']); MK = dict(zip(z['i'].tolist(), z['m']))
        ends = {}
        for b in bs:
            m0 = b['mask_frame']; e = m0
            while e + 1 < len(t) and t[e + 1] - t[m0] <= 1.0 + 1e-6: e += 1
            ends.setdefault(e, []).append(b)
        buf = deque(maxlen=int(1.1 * fps) + 12); last = max(ends)
        for fr in sim31.frames(q, 'S'):
            i = fr['i']
            if i > last: break
            if fr['gap'] and i > 0: buf.clear()
            f = dict(k=i, t=float(fr['sim_t']), rgb=cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), R=R[i], C=C[i], nr=np.asarray(fr['normal'], float),
                     h=float(fr['height']), gap=bool(fr['gap']), cells=None)
            f['fl'] = (f['nr'], f['h']); buf.append(f)
            for b in ends.get(i, []):
                frs = [g for g in buf if g['k'] >= b['mask_frame'] - 8]
                masks = {g['k']: TB.unpack(MK[g['k']]) for g in frs if g['k'] in MK}
                r = run_birth(b, frs, masks, K) if b['mask_frame'] in masks else None
                if r is None: nfail += 1
                else: OUTD[b['key']] = r
        print(SET, key, len(OUTD), flush=True)
json.dump(OUTD, open(f'{N}/t45b/out/bv45b_{SET}' + ('.dev' if LIMIT else '') + '.json', 'w'), default=float)
print(SET, 'standing births tested', len(OUTD), 'failed', nfail)
