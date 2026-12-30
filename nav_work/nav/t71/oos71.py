"""t71/oos71.py SET TAG...: T71 one-object rule at the DETECTOR output, before the hold (design 055 §121). Env IN / OUT chunk dirs (C12_S3+S4
format), P71='K=V,..' overrides, LOG71 = jsonl of events. Every confirmed region of every frame:
- per-pixel static test (lib71.stat_maps) against neighbours on BOTH sides at lags LAGS (past and future sides separate; a side with no
  frame at those lags uses the clip's first / last frame if >= 4 frames away; px out of view at every neighbour of a side are unknown).
- WS (whole region is static structure): every available side has >= WST of the region testable, >= WSB of the testable px static and
  <= WSD clearly different, the longest lag >= WSL, and CRM (t70lib.crm, lags 2/4/8 against the boundary's own static parallax) does not
  say 'moving' in either direction -> the region is static background: dropped from the output at that frame.
- SP (one-object split, user rule 2026-11-10 / 2026-12-29): tex69 texture regions of the crop; a sub-region inside the mask is MOVING if
  >= SPMV of its testable px differ on BOTH sides, STATIC if on every available side >= 0.5 is testable, >= SPB static, <= SPD different
  and the longest lag >= SPL. If >= 1 sub-region moves, static sub-regions are removed; the kept mask = the connected piece holding the most
  moving px, and only if it keeps >= SPK of the region. Unknown (untestable) sub-regions are never removed.
Off (WS=0, SP=0) = input unchanged."""
import sys, os, glob, pickle, json, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t71'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C
import bg66 as BG
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t69'); import tex69 as TX
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t70'); import t70lib as T7
import lib71 as L7
import numpy as np, cv2
BG.BP['SHO'] = 1
H, W = C.H, C.W
P = dict(WS=1, SP=1, LAGS=(8, 16), WST=0.6, WSB=0.95, WSD=0.02, WSL=8, CRMG=1, WSB1=1, AMIN=30, MSMIN=15, SPMV=0.2, SPB=0.9, SPD=0.05, SPL=16, SPK=0.3, WSBD=0, WSBT=0.6)
for kv in [x for x in os.environ.get('P71', '').split(',') if x]:
    k, v = kv.split('='); P[k] = type(P[k])(eval(v)) if not isinstance(P[k], tuple) else eval(v)
def pack(m): return np.packbits(m.ravel())


def process(clip, f, m, ex, log):
    a = int(m.sum())
    if a < P['AMIN']: return m, None
    past, fut = L7.side_lags(clip, f, P['LAGS'])
    R = L7.stat_maps(clip, f, m, ex, past, fut)
    if R is None or not R['sides']: return m, None
    y0, y1, x0, x1 = R['box']; mr = R['mr']; sides = R['sides']
    fr = L7.frac(sides, mr); info = dict(fr={s: [round(float(x), 3) for x in q] for s, q in fr.items()})
    if P['WS'] and all(q[0] >= P['WST'] and q[1] >= P['WSB'] and q[2] <= P['WSD'] for q in fr.values()) and max(q[3] for q in fr.values()) >= P['WSL']:
        cr = [T7.crm(clip, f, m, d_, ex)[0] for d_ in (1, -1)] if P['CRMG'] else []
        info['crm'] = cr
        if 'moving' not in cr: info['act'] = 'ws'; return None, info
    # r2 (WSBD=1): tier B is refused when any reliably testable side (>= WSBT of the region testable) shows clear change (> WSD different):
    # one-sided change is the region's own start / stop / looming (dev r1: 26 of 31 tier-B drops on s280/s281 were true movers so)
    wsbd_ok = not P['WSBD'] or not any(q[0] >= P['WSBT'] and q[2] > P['WSD'] for q in fr.values())
    if P['WSB1'] and wsbd_ok and len(sides) == 2 and max(q[3] for q in fr.values()) >= P['WSL']:
        # tier B: px static on >= 1 side (cover / reveal by another mover on the other side), none different on both sides; needs CRM
        # 'static' in >= 1 direction and 'moving' in none (positive static evidence at the boundary, not only self-cover)
        t1 = sides[-1][0] | sides[1][0]; tt = t1 & mr; nt = max(int(tt.sum()), 1)
        b1 = float(((sides[-1][1] | sides[1][1]) & tt).sum() / nt); mv = float((sides[-1][2] & sides[1][2] & tt).sum() / nt)
        info['b1'] = [round(tt.sum() / max(a, 1), 3), round(b1, 3), round(mv, 3)]
        if tt.sum() >= P['WST'] * a and b1 >= P['WSB'] and mv <= P['WSD']:
            cr = info.get('crm') or [T7.crm(clip, f, m, d_, ex)[0] for d_ in (1, -1)]
            info['crm'] = cr
            if 'moving' not in cr and 'static' in cr: info['act'] = 'wsb'; return None, info
    if P['SP'] and len(sides) == 2:
        S = TX.segment(np.ascontiguousarray(clip.img(f)[y0:y1, x0:x1]), TX.palette(clip)); lab = S['lab']; n = S['n']
        ins = np.bincount(lab[mr], minlength=n); tot = np.bincount(lab.ravel(), minlength=n)
        bothd = sides[-1][2] & sides[1][2] & mr
        mov, sta = [], []
        for i in range(n):
            if ins[i] < P['MSMIN'] or ins[i] < 0.5 * tot[i]: continue
            sel = (lab == i) & mr; q = L7.frac(sides, sel)
            tb = sides[-1][0] & sides[1][0] & sel
            if tb.sum() >= 0.5 * sel.sum() and (bothd & sel).sum() >= P['SPMV'] * max(tb.sum(), 1): mov.append(i)
            elif all(x[0] >= 0.5 and x[1] >= P['SPB'] and x[2] <= P['SPD'] for x in q.values()) and max(x[3] for x in q.values()) >= P['SPL']: sta.append(i)
        if mov and sta:
            keep = mr & ~np.isin(lab, sta)
            n2, lb2 = cv2.connectedComponents(keep.astype(np.uint8), connectivity=8)
            if n2 > 1:
                cnt = np.bincount(lb2[bothd & keep], minlength=n2); cnt[0] = 0
                kk = lb2 == int(np.argmax(cnt)) if cnt.max() > 0 else np.zeros_like(keep)
                if kk.sum() >= P['SPK'] * a:
                    out = np.zeros((H, W), bool); out[y0:y1, x0:x1] = kk
                    info.update(act='split', rem=int(a - kk.sum()), nmov=len(mov), nsta=len(sta)); return out, info
    return m, info


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    lg = open(os.environ.get('LOG71', f'{OUT}/oos71.jsonl'), 'a'); tt = time.time(); nfr = 0; cnt = dict(regions=0, ws=0, wsb=0, split=0, split_px=0)
    for tag in tags:
        clip = C.clip_of(st, tag); t1 = time.time(); nf = 0
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); nf += A['b'] - A['a'] + 1
            if not P['WS'] and not P['SP']:
                pickle.dump(A, open(f'{OUT}/{os.path.basename(fn)}', 'wb')); continue
            fr = {}
            for f, v in A['frames'].items():
                allm = [C.up(p) for _, p in v]; nv = []
                for j, (oi, p) in enumerate(v):
                    ex = np.zeros((H, W), bool)
                    for jj, mm in enumerate(allm):
                        if jj != j: ex |= mm
                    cnt['regions'] += 1
                    k, info = process(clip, f, allm[j], ex, lg)
                    if info and info.get('act'):
                        cnt[info['act']] += 1; cnt['split_px'] += info.get('rem', 0)
                        lg.write(json.dumps(dict(tag=tag, f=int(f), oi=int(oi), a=int(allm[j].sum()), **info), default=str) + '\n')
                    if k is None: continue
                    nv.append((oi, p if k is allm[j] else pack(k)))
                fr[f] = nv
            Bd = dict(A); Bd['frames'] = fr; Bd['oos71'] = dict(P)
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        with open(f'{OUT}/time71_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf}\n')
    print(f'oos71 {st} {len(tags)} tags {nfr} frames {cnt} {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
