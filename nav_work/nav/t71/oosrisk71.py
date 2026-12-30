"""t71/oosrisk71.py OUTJSON ST:LOG:INDIR:OUTDIR ...: for every oos71 event (ws / wsb drop, split) the overlap of the input region (and of the removed
part) with the truth mover. on_mover = >= 10 % of the region on the truth dilated 17x17 (the scorer's false rule inverted).
Truth: twin / sim truth59 (lk51.truth_half); yard y61 t61/truth, dY t60/truth class maps (>= 10 = mover). dP has no per-px truth here -> None."""
import sys, os, glob, pickle, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t71'); sys.path.insert(0, f'{N}/t66'); import common61b as C
sys.path.insert(0, f'{N}/t59'); import sc59
import truth59 as TR
import numpy as np, cv2
import lk51 as LK, render44 as R4
H, W = C.H, C.W; K17 = np.ones((17, 17), np.uint8)
rows = []
for spec in sys.argv[2:]:
    st, lg, ind, oud = spec.split(':'); ev = [json.loads(l) for l in open(lg)]
    bytag = {}
    for e in ev: bytag.setdefault(e['tag'], []).append(e)
    for tag, es in bytag.items():
        fs = {e['f'] for e in es}; FR = {}; FO = {}
        for D_, X_ in ((ind, FR), (oud, FO)):
            for fn in sorted(glob.glob(f'{D_}/{tag}_*.pkl')):
                A = pickle.load(open(fn, 'rb'))
                for f, v in A['frames'].items():
                    if f in fs: X_[f] = dict(v)
        tdir = {'yard61': f'{N}/t61/truth', 'dY': f'{N}/t60/truth'}.get(st)
        S = Z = None
        if tdir is None and st != 'dP':
            try: S = TR.seg(tag); Z = C.clip_of(st, tag).Z
            except Exception as x: print('no truth', st, tag, x)
        for e in es:
            m = C.up(FR[e['f']][e['oi']]); tm = None
            mo = C.up(FO[e['f']][e['oi']]) if e['oi'] in FO.get(e['f'], {}) else np.zeros_like(m); rm = m & ~mo
            if tdir:
                p = f"{tdir}/{tag}/{e['f']:06d}.png"; c = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
                tm = None if c is None else cv2.resize((c >= 10).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            elif S is not None:
                tm = LK.truth_half(S, Z, e['f'], R4)
            r = dict(st=st, tag=tag, f=e['f'], oi=e['oi'], act=e['act'], a=int(m.sum()), rem=e.get('rem'), crm=e.get('crm'))
            if tm is not None:
                td = cv2.dilate(tm.astype(np.uint8), K17) > 0
                r.update(truth=int(tm.sum()), on_d=round(float((m & td).sum() / max(m.sum(), 1)), 3), on_t=int((m & tm).sum()), rem_t=int((rm & tm).sum()), rem_d=round(float((rm & td).sum() / max(rm.sum(), 1)), 3))
                r['on_mover'] = bool(r['on_d'] >= 0.1 and tm.sum() > 0)
            rows.append(r)
json.dump(rows, open(sys.argv[1], 'w'))
import collections
c = collections.Counter((r['st'], r['act'], r.get('on_mover')) for r in rows)
for k, v in sorted(c.items(), key=str): print(k, v)
