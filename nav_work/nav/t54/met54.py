"""t54/met54.py: PHASE 1 metrics of the depth memory against the twin's TRUE depth (depth/TAG.npz from rend54) -> res/phase1.md.
Static metrics use textured px (the px the detector tests) outside the mover (truth mask dilated 3 px). Distance band = TRUE depth.
coverage = known fraction; inverse-depth error |rho_mem - rho_true| (1/m; 'edge-tol' = best truth value in 3x3); interval hit = true rho in
[lo, hi] (3x3 tolerant); occlusion edges: truth edge = 3x3 max/min inverse depth > 1.5 and difference > 0.1 /m; recall / precision within 2 px;
tolerance = half width of the displacement interval accepted as static (half px, median over lags), T53n vs memory (known px).
Failure windows: box px = truth mover mask dilated 2 (tex), ring = dilated 15 minus box; contradiction fractions with T53n gain vs memory gain."""
import glob, json, numpy as np, cv2
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t54'; N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
GROUPS = dict(normal=['t42v_l_s217', 't42v_l_s218'], PEER=['t54e_l_s276'], STILL=['t54d_l_s275'])
BANDS = [(0, 0.6), (0.6, 1.5), (1.5, 3.0), (3.0, 99)]
WIN = [('s217 3944-3955', 't42v_l_s217', 3944, 3955), ('s233 2357-2368', 't42v_l_s233', 2357, 2368), ('s270 5746-5756 (diag only)', 't54a_l_s270', 5746, 5756)]
K3 = np.ones((3, 3), np.uint8); K5 = np.ones((5, 5), np.uint8)
f32 = lambda a: a.astype(np.float32)


def load(tag):
    fs = sorted(glob.glob(f'{D}/out/{tag}_*.samp.npz'))
    S = np.load(fs[0]); T = np.load(f'{D}/depth/{tag}.npz')
    mv = np.unpackbits(T['mover'], axis=-1)[..., :180].astype(bool)
    idx = {int(f): i for i, f in enumerate(T['frames'])}
    return S, T, mv, idx


def edges(inv):
    mx = cv2.dilate(inv, K3); mn = cv2.erode(inv, K3)
    return (mx > 1.5 * np.maximum(mn, 1e-3)) & (mx - mn > 0.1)


def per_frame(S, i, ti, mvm):
    tex = S['tex'][i]; lo, hi, rc = f32(S['lo'][i]), f32(S['hi'][i]), f32(S['rc'][i]); kn = np.isfinite(lo)
    ok = np.isfinite(ti); stat = tex & ok & ~cv2.dilate(mvm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    tmx = cv2.dilate(np.nan_to_num(ti), K3); tmn = cv2.erode(np.where(ok, ti, 1e3).astype(np.float32), K3)
    err = np.abs(rc - ti); err3 = np.where(np.isfinite(rc), np.where((rc >= tmn) & (rc <= tmx), 0, np.minimum(np.abs(rc - tmn), np.abs(rc - tmx))), np.nan)
    hit = (hi >= tmn) & (lo <= tmx)
    te = edges(np.where(ok, ti, 0).astype(np.float32)) & ok; me = S['edge'][i]
    te2 = cv2.dilate(te.astype(np.uint8), K5) > 0; me2 = cv2.dilate(me.astype(np.uint8), K5) > 0; kn5 = cv2.dilate(kn.astype(np.uint8), K5) > 0
    return dict(stat=stat, kn=kn, ti=ti, err=err, err3=err3, hit=hit, tolN=f32(S['tolN'][i]), tolM=f32(S['tolM'][i]),
                ed=(int((te & me2).sum()), int(te.sum()), int((te & kn5 & me2).sum()), int((te & kn5).sum()), int((me & te2).sum()), int(me.sum())))


def table_group(tags):
    acc = {b: dict(n=0, k=0, e=[], e3=[], h=[], tn=[], tm=[], tna=[]) for b in BANDS}; ed = np.zeros(6); cov_t = []; onmv = [0, 0]
    for tag in tags:
        S, T, mv, idx = load(tag); Z = np.load(f'{N}/diag45/out/{tag}.pose45.npz'); sp = Z['tspeed']; tt = Z['sim_t']
        for i, f in enumerate(S['frames']):
            f = int(f)
            if f not in idx: continue
            ti = f32(T['inv'][idx[f]]); m = mv[idx[f]]
            if not np.isfinite(ti).any(): continue
            d = per_frame(S, i, ti, m); ed += d['ed']
            cov_t.append((float(tt[f] - tt[0]), float(d['kn'][d['stat']].mean()) if d['stat'].any() else np.nan))
            if sp[f] > 0.1:   # memory on a MOVING mover = corrupted memory
                mm = m & S['tex'][i]; onmv[0] += int((mm & d['kn']).sum()); onmv[1] += int(mm.sum())
            dep = 1 / np.maximum(ti, 1e-3)
            for b in BANDS:
                s = d['stat'] & (dep >= b[0]) & (dep < b[1]); k = s & d['kn']; a = acc[b]
                a['n'] += int(s.sum()); a['k'] += int(k.sum()); a['e'] += list(d['err'][k]); a['e3'] += list(d['err3'][k]); a['h'] += list(d['hit'][k])
                a['tn'] += list(d['tolN'][k]); a['tm'] += list(d['tolM'][k]); a['tna'] += list(d['tolN'][s])
    return acc, ed, cov_t, onmv


def fmt(x, p=50, nd=3):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return '-' if not len(x) else f'{np.percentile(x, p):.{nd}f}'


def main():
    L = ['# T54 phase 1: static depth memory vs TRUE depth (met54.py)', '',
         'Static textured px (tested px of the detector), mover excluded. Band = true depth. err = |rho_mem - rho_true| 1/m (median / p90; edge-tol = best of 3x3 truth). '
         'hit = true rho inside the stored interval [lo, hi]. tol = accepted static displacement half width (half px, median over lags): T53n (free gain, neighbour rule) vs memory, on known px; '
         'T53n(all) = T53n on all px of the band.', '',
         '| group | band m | px | coverage | err med | err p90 | err edge-tol med/p90 | rel err med | hit | tol T53n (known) | tol mem (known) | tol T53n (all) |', '|' + '---|' * 12]
    out = {}
    for g, tags in GROUPS.items():
        acc, ed, cov_t, onmv = table_group(tags); out[g] = (acc, ed, cov_t, onmv)
        for b in BANDS:
            a = acc[b]; e = np.array(a['e'], float)
            rel = e / np.array([0.5 * (b[0] + min(b[1], 6))]) if len(e) else e
            L.append(f"| {g} | {b[0]}-{b[1] if b[1] < 99 else 'inf'} | {a['n']} | {a['k'] / max(a['n'], 1):.3f} | {fmt(a['e'])} | {fmt(a['e'], 90)} | {fmt(a['e3'])}/{fmt(a['e3'], 90)} | "
                     f"{fmt(e * 0.5 * (b[0] + min(b[1], 6)), 50, 2)} | {np.mean(a['h']) if a['h'] else float('nan'):.3f} | {fmt(a['tn'], 50, 1)} | {fmt(a['tm'], 50, 1)} | {fmt(a['tna'], 50, 1)} |")
    L += ['', 'rel err med = err x band mid depth (approx. relative depth error).', '',
          '| group | occl. edge recall (all truth edges) | recall (truth edges in known area) | precision | memory px on a MOVING mover / mover tex px |', '|---|---|---|---|---|']
    for g, (acc, ed, cov_t, onmv) in out.items():
        L.append(f'| {g} | {ed[0] / max(ed[1], 1):.3f} ({int(ed[1])}) | {ed[2] / max(ed[3], 1):.3f} ({int(ed[3])}) | {ed[4] / max(ed[5], 1):.3f} ({int(ed[5])}) | {onmv[0]} / {onmv[1]} |')
    L += ['', '## Coverage over time (known fraction of static tex px, mean per time bin)', '', '| group | 0-60 s | 60-150 s | 150-300 s | 300-450 s | 450+ s |', '|---|---|---|---|---|---|']
    for g, (acc, ed, cov_t, onmv) in out.items():
        c = np.array(cov_t, float); row = []
        for a, b in ((0, 60), (60, 150), (150, 300), (300, 450), (450, 1e9)):
            s = c[(c[:, 0] >= a) & (c[:, 0] < b), 1] if len(c) else []
            row.append(fmt(s, 50, 3) + f' (mean {np.nanmean(s):.3f})' if len(s) else '-')
        L.append(f'| {g} | ' + ' | '.join(row) + ' |')
    L += ['', '## Failure windows (gate): box = truth mover px (tex, dil 2); ring = static tex px 2-15 px around it', '',
          '| window | frames | box px | box known | box tol T53n | box tol mem (known) | box con T53n | box con mem | ring px | ring known | ring tol T53n | ring tol mem (known) | ring con T53n | ring con mem |', '|' + '---|' * 14]
    G = {}
    for nm, tag, a, b in WIN:
        S, T, mv, idx = load(tag); fi = {int(f): i for i, f in enumerate(S['frames'])}
        r = dict(bx=0, bk=0, btn=[], btm=[], bcn=0, bcm=0, rx=0, rk=0, rtn=[], rtm=[], rcn=0, rcm=0, nf=0)
        for f in range(a, b + 1):
            if f not in fi or f not in idx: continue
            i = fi[f]; m = mv[idx[f]]; tex = S['tex'][i]; kn = np.isfinite(f32(S['lo'][i])); r['nf'] += 1
            bx = (cv2.dilate(m.astype(np.uint8), K5) > 0) & tex
            rg = (cv2.dilate(m.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), K5) > 0) & tex
            for p, sel in (('b', bx), ('r', rg)):
                r[p + 'x'] += int(sel.sum()); r[p + 'k'] += int((sel & kn).sum())
                r[p + 'tn'] += list(f32(S['tolN'][i])[sel & kn]); r[p + 'tm'] += list(f32(S['tolM'][i])[sel & kn])
                r[p + 'cn'] += int((S['conN'][i] & sel).sum()); r[p + 'cm'] += int((S['conM'][i] & sel).sum())
        G[nm] = r
        L.append(f"| {nm} | {r['nf']} | {r['bx']} | {r['bk'] / max(r['bx'], 1):.2f} | {fmt(r['btn'], 50, 1)} | {fmt(r['btm'], 50, 1)} | {r['bcn'] / max(r['bx'], 1):.3f} | {r['bcm'] / max(r['bx'], 1):.3f} | "
                 f"{r['rx']} | {r['rk'] / max(r['rx'], 1):.2f} | {fmt(r['rtn'], 50, 1)} | {fmt(r['rtm'], 50, 1)} | {r['rcn'] / max(r['rx'], 1):.3f} | {r['rcm'] / max(r['rx'], 1):.3f} |")
    open(f'{D}/res/phase1.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    json.dump({k: {kk: (vv if not isinstance(vv, list) else len(vv)) for kk, vv in v.items()} for k, v in G.items()}, open(f'{D}/res/phase1_gate.json', 'w'))


if __name__ == '__main__':
    main()
