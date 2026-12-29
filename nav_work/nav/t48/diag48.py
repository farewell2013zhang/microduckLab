"""t48/diag48.py: stage diagnosis of every T47-missed visible moving segment (t47/res/eval47.json).
`run K` (worker K of 2) -> out/diag/{tag}_{f0}.pkl ; `sum` -> res/diag48.md (stage counts, by tag set and distance)."""
import sys, os, json, pickle, collections, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t48'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, core48 as C
import render44 as R4
N = M.N; D = f'{N}/t48'; OUT = f'{D}/out/diag'; TUNE = ('t42v_l_s217', 't42v_l_s218')
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)


def classify(m, d8, d16):
    a = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
    return bool(i8 >= 0.3 * a or i8 >= 75), bool(i16 < 0.1 * a)


def verify_dbg(F, body):
    """ref47.verify with the failing sub-tests listed"""
    why = []; out = []
    for (lo, hi) in [(-8, 8), (-16, 16), (-30, 30)]:
        f = Q.body_motion(F, body, lo, hi)
        if f is None: why.append(f'win{hi}:none'); continue
        f['win'] = (lo, hi); fl = []
        if f['z'] < Q.P2['VZ']: fl.append('z')
        if f['g'] < M.P['D0']: fl.append('g')
        if f['agree'] < Q.P2['VAGREE']: fl.append('agree')
        if f['dirr'] < M.P['DIRR']: fl.append('dirr')
        if f['grel'] < max(M.P['D0'], M.P['RFRAC'] * f['g']): fl.append('grel')
        f['ok'] = not fl; out.append(f)
        if fl: why.append(f'win{hi}:' + '+'.join(fl))
    okany = any(f['ok'] for f in out)
    if not okany: why.append('nowin')
    fb = Q.body_motion(F, body, -16, -1); fa = Q.body_motion(F, body, 1, 16)
    if fb and fa and fb['z'] >= 3 and fa['z'] >= 3:
        vb = np.array(fb['v'] + [fb['zoom']]); va = np.array(fa['v'] + [fa['zoom']])
        if vb @ va <= 0: why.append('beforeafter')
    vote = dict(w=0, a=0)
    fm = [f for f in out if f['win'] == (-16, 16)]
    if fm:
        f = fm[0]; js = Q.js_of(F, -16, 16)
        _, _, lr, inf = Q.pix_lr(F, body & F['tex'], js, f['v'], f['zoom'], f['c'], f['rad'])
        vote = dict(w=int((inf & (lr > Q.P2['LR'])).sum()), a=int((inf & (lr < -Q.P2['LR'])).sum()))
    if vote['w'] < 10: why.append('votew')
    if vote['a'] > Q.P2['VAG'] * (vote['w'] + vote['a']): why.append('vote20')
    tj = Q.traj(F, body)
    if tj is None: why.append('traj:none')
    elif not tj['ok']:
        fl = []
        if tj['g'] < M.P['D0']: fl.append('g')
        if tj['r2'] < Q.P2['TR2']: fl.append('r2')
        if tj['cos'] < Q.P2['TCOS']: fl.append('cos')
        if not 0.2 <= tj['ratio'] <= 5.0: fl.append('ratio')
        why.append('traj:' + '+'.join(fl))
    return why, vote, tj


def frame_diag(clip, f, S, store):
    F = C.build_F(clip, f, store=store)
    tm = R4.mask_of(S, f) if clip.Z['npx'][f] > 0 else np.zeros((640, 360), bool)
    tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
    bm = M.P['BM']; band = np.zeros((M.H, M.W), bool); band[:bm] = band[-bm:] = True; band[:, :bm] = band[:, -bm:] = True
    texraw = (F['l1'] >= M.P['GMIN']) & tmh; tex = F['tex'] & tmh
    V = F['V'][:, tex]; lag = np.abs(F['lag'])
    r = dict(f=f, npx=int(tmh.sum()), dist=float(clip.Z['dist'][f]), sp=float(clip.Z['tspeed'][f]),
             border=int((tmh & band).sum()), border_frac=float((tmh & band).sum() / max(tmh.sum(), 1)),
             touch=bool((tmh & band).any()), texraw=int(texraw.sum()), tex=int(tex.sum()),
             vshort=float(V[lag <= 4].mean()) if tex.sum() else 0.0, vlong=float(V[lag >= 16].mean()) if tex.sum() else 0.0,
             nvalid=int((V.sum(0) >= 6).sum()) if tex.sum() else 0,
             mv=int((F['mv'] & d8).sum()), zmax=float(F['zbest'][tex].max()) if tex.sum() else 0.0,
             gmed=float(np.median(F['gbest'][tex])) if tex.sum() else 0.0,
             fmed=float(np.median(F['FM'][:, tex][lag == 8])) if tex.sum() else 0.0)
    regs = []
    lab, edge = Q.zones(F)
    for kind in ('regs', 'cand'):
        for g in F[kind]:
            h, _ = classify(g['mask'], d8, d16)
            if not h: continue
            ft = g['fit']; rr = dict(kind=kind, npx=g['npx'], z=ft['z'], g=ft['g'], agree=ft['agree'], dirr=ft['dirr'], grel=ft.get('grel'), win=ft['win'])
            body, _ = Q.fill_body(F, lab, edge, g['mask'], g['fit'])
            if body is None: rr['body'] = None
            else:
                bh, _ = classify(body, d8, d16); rr['body'] = dict(hit=bh, area=int(body.sum()), iou=Q.iou(body, tmh))
                if bh:
                    ok, bf, ws, ex = Q.verify(F, body)
                    why, vote, tj = verify_dbg(F, body)
                    rr['body'].update(ok=ok, strict=ex['strict'], why=why, vote=vote,
                                      traj=None if tj is None else dict(g=tj['g'], r2=tj['r2'], cos=tj['cos'], ratio=tj['ratio']))
            regs.append(rr)
    r['regs'] = regs
    # frame stage (furthest reached)
    st = 0
    if r['nvalid'] >= 8: st = 1
    if st == 1 and r['mv'] >= M.P['RMIN']: st = 2
    if st == 2 and regs: st = 3
    if st == 3 and any(x['body'] and x['body']['hit'] for x in regs): st = 4
    if st == 4 and any(x['body'] and x['body'].get('strict') for x in regs): st = 5
    r['stage'] = st
    return r


def segs():
    J = json.load(open(f'{N}/t47/res/eval47.json'))
    return [s for s in J['seg'] if not s['detected']]


def run(K):
    os.makedirs(OUT, exist_ok=True)
    L = segs(); clips = {}; Ss = {}
    for i, s in enumerate(L):
        if i % 2 != K: continue
        fn = f"{OUT}/{s['tag']}_{s['f0']}.pkl"
        if os.path.exists(fn): continue
        tag = s['tag']
        if tag not in clips: clips[tag] = M.Clip(tag); Ss[tag] = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
        t0 = time.time()
        rows = [frame_diag(clips[tag], f, Ss[tag], tag in TUNE) for f in range(s['f0'], s['f1'] + 1)]
        pickle.dump(dict(seg=s, rows=rows), open(fn, 'wb'))
        print(f"{tag} {s['f0']}-{s['f1']} stages {[r['stage'] for r in rows]} {time.time() - t0:.0f}s", flush=True)
    print('WORKER DONE', K, flush=True)


SN = ['0 flow/colour validity (< 8 textured px with >= 6 valid lags on target)', '1 mover pixels (< 10 on target)',
      '2 region forming (mover px but no region on target)', '3 body filling (region but no filled body on target)',
      '4 one-body test (body but none strict)', '5 3-frame confirmation (strict on 1-2 frames, or not linked)',
      '6 tracking / segment carry (>= 3 strict frames, still no output)']


def summ():
    import glob
    P = [pickle.load(open(fn, 'rb')) for fn in sorted(glob.glob(f'{OUT}/*.pkl'))]
    def bins(d): return '<0.6' if d < 0.6 else '0.6-1.5' if d < 1.5 else '1.5-3' if d < 3 else '>3'
    rows = []
    for p in P:
        s = p['seg']; R = p['rows']; st = max(r['stage'] for r in R); nstrict = sum(r['stage'] == 5 for r in R)
        kill = st if st < 5 else (5 if nstrict < 3 else 6)
        if st == 5 and nstrict >= 3:
            fs = [r['f'] for r in R if r['stage'] == 5]
            # linked? consecutive within gap 3
            runs = 1; best = 1
            for a, b in zip(fs, fs[1:]): runs = runs + 1 if b - a <= 3 else 1; best = max(best, runs)
            if best < 3: kill = 5
        why = collections.Counter()
        for r in R:
            if r['stage'] == 4:
                for x in r['regs']:
                    if x['body'] and x['body']['hit'] and not x['body'].get('strict'):
                        for w in set(x['body']['why']): why[w.split(':')[0] + (':' + w.split(':')[1] if w.startswith('traj') else '')] += 1
                        break
        mid = R[len(R) // 2]
        rows.append(dict(tag=s['tag'], f0=s['f0'], f1=s['f1'], n=len(R), kill=kill, dist=mid['dist'], dbin=bins(mid['dist']),
                         npx=int(np.median([r['npx'] for r in R])), touch=np.mean([r['touch'] for r in R]),
                         bfrac=float(np.median([r['border_frac'] for r in R])), tex=int(np.median([r['tex'] for r in R])),
                         texraw=int(np.median([r['texraw'] for r in R])), vs=float(np.median([r['vshort'] for r in R])),
                         vl=float(np.median([r['vlong'] for r in R])), mv=int(np.median([r['mv'] for r in R])),
                         zmax=float(np.median([r['zmax'] for r in R])), gmed=float(np.median([r['gmed'] for r in R])),
                         fmed=float(np.median([r['fmed'] for r in R])), sp=float(np.median([r['sp'] for r in R])),
                         stages=collections.Counter(r['stage'] for r in R), why=why, nstrict=nstrict))
    out = ['# t48 stage diagnosis of the T47-missed visible moving segments', '',
           'Per frame the furthest stage reached on the truth target; per segment the furthest stage over its frames = the stage that killed it.',
           'Tune = s217 + s218, held-out = s233 (counts only; no s233 detail was used for design).', '']
    for nm, sel in (('all', lambda r: True), ('tune s217+s218', lambda r: r['tag'] in TUNE), ('held-out s233', lambda r: r['tag'] not in TUNE)):
        rs = [r for r in rows if sel(r)]
        out += [f'## killing stage, {nm} (n={len(rs)})', '', '| stage | segments | <0.6 m | 0.6-1.5 | 1.5-3 | >3 m | target touches border (median frames) |', '|---|---|---|---|---|---|---|']
        for k, sn in enumerate(SN):
            ks = [r for r in rs if r['kill'] == k]
            out.append(f"| {sn} | {len(ks)} | " + ' | '.join(str(sum(r['dbin'] == b for r in ks)) for b in ('<0.6', '0.6-1.5', '1.5-3', '>3')) +
                       f" | {sum(r['touch'] >= 0.5 for r in ks)} |")
        out.append('')
        w = collections.Counter()
        for r in rs:
            if r['kill'] == 4: w.update(r['why'])
        if w: out += ['one-body sub-test failures (frame counts, segments killed at stage 4): ' + ', '.join(f'{k} {v}' for k, v in w.most_common()), '']
    out += ['## per segment', '', '| tag | frames | n | kill | dist m | speed | mask half px | border frac | tex raw/after BM | valid short/long lags | flow lag8 px | mover px | zmax | frame stages | strict frames | one-body fails |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: (r['tag'] not in TUNE, r['dist'])):
        out.append(f"| {r['tag'][-4:]} | {r['f0']}-{r['f1']} | {r['n']} | {r['kill']} | {r['dist']:.2f} | {r['sp']:.2f} | {r['npx']} | {r['bfrac']:.2f} | {r['texraw']}/{r['tex']} | "
                   f"{r['vs']:.2f}/{r['vl']:.2f} | {r['fmed']:.1f} | {r['mv']} | {r['zmax']:.1f} | {dict(sorted(r['stages'].items()))} | {r['nstrict']} | "
                   + ', '.join(f'{k} {v}' for k, v in r['why'].most_common(4)) + ' |')
    open(f'{D}/res/diag48.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out[:60]))


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(int(sys.argv[2]))
    else: summ()
