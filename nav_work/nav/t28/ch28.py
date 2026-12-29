"""t28/ch28.py SUF [SCDIR]: chain-force births (ACQ) for the 12 tuning recs: per force the chain's evidence (t28/out/TAG.ch_SUF.jsonl) joined
with the rows (t28/out/TAG.trk_SUF.jsonl) and the v19 frames (sc/frames_TAG_SUF_v19.npz) -> outcome (right/wrong-born, W, ON, len,
trusted at once). Prints the table of cues with AUC (right > wrong; count and frame-weighted: wrong weighted by W, right by ON) and
writes res/ch28_SUF.json (one record per accepted force)."""
import sys, json, math, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; T28 = f'{N}/t28'
suf = sys.argv[1]; SC = sys.argv[2] if len(sys.argv) > 2 else f'{T28}/sc'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]


def segs(rows, trk, on):
    """seg27 logic: lock segments by birth row -> dict birth_i -> (kind, end_j, right, W, ON)"""
    n = len(trk); S = {}; prevp = ''; prevst = ''; i = 0
    while i < n:
        r = rows[i]
        if r['st'] == 'track' and not (isinstance(r['tr'], list) and r['tr'] and r['tr'][-1] == 'hold') and (prevst != 'track' or r['path'] != prevp):
            p = r['path']; pre = p.split('@')[0] if '@' in p else 'net'; kind = pre
            if pre == 'mem':
                t = r['tr']; kind = t[-1] if (isinstance(t, list) and t and t[-1] in ('mem', 'chain')) else 'mem?'
            j = i
            while j + 1 < n and rows[j + 1]['st'] == 'track' and rows[j + 1]['path'] == p: j += 1
            seg = np.arange(i, j + 1)
            S[i] = (kind, j, bool(on[i]), int((trk[seg] & ~on[seg]).sum()), int((trk[seg] & on[seg]).sum()))
            prevp, prevst = p, 'track'; i = j + 1; continue
        prevp = r['path']; prevst = r['st']; i += 1
    return S


def feats(c, Z, i, vis):
    h = c['h']; f = {}
    f['hits'] = c['hits']; f['nh'] = len(h); f['span'] = (h[-1]['i'] - h[0]['i']) / 2.0
    f['gaps'] = sum(max(0, x['k'] // 2 - 1) for x in h[1:])
    f['trv'] = c['trv']; f['speed'] = math.hypot(c['fu'], c['fv']); f['nst'] = c['nst']
    E = [x['e'] for x in h if 'e' in x]; Wv = [x['w'] for x in h if 'w' in x]
    f['ns'] = c['ns']; f['sfrac'] = float(np.mean([x['s'] for x in h]))
    if E:
        f['e_mean'] = float(np.mean(E)); f['e_min'] = float(np.min(E)); f['e_med'] = float(np.median(E)); f['e_last'] = E[-1]
        f['e_first'] = E[0]
        f['e_fl'] = float(np.mean([x['e'] - x.get('g75', 0) for x in h if 'e' in x]))
        f['ns_first3'] = sum(x['s'] for x in h[:3])
    if Wv: f['w_mean'] = float(np.mean(Wv)); f['w_max'] = float(np.max(Wv))
    em = [x['em'] for x in h if 'em' in x]
    if em: f['em_mean'] = float(np.mean(em))
    lt = [x['lt'] for x in h if 'lt' in x]
    if lt: f['light'] = float(np.mean(lt)); f['light_max'] = float(np.max(lt))
    dl = [x['L'][0] - x['Lr'][0] for x in h if 'L' in x and 'Lr' in x]
    dab = [math.hypot(x['L'][1] - x['Lr'][1], x['L'][2] - x['Lr'][2]) for x in h if 'L' in x and 'Lr' in x]
    if dl: f['dL'] = float(np.mean(dl)); f['dab'] = float(np.mean(dab)); f['contrast'] = float(np.mean([abs(a) + b for a, b in zip(dl, dab)]))
    Ls = [x['Ls'] for x in h if 'Ls' in x]
    if Ls: f['tex'] = float(np.mean(Ls))
    Lab = np.array([x['L'] for x in h if 'L' in x])
    if len(Lab) >= 2: f['col_var'] = float(np.mean(np.linalg.norm(Lab - Lab.mean(0), axis=1)))
    A = np.array([x['area'] for x in h], float)
    f['area'] = float(A[-1]); f['area_med'] = float(np.median(A)); f['area_cv'] = float(A.std() / max(A.mean(), 1)); f['area_rng'] = float(A.max() / max(A.min(), 1))
    asp = np.array([x['bb'][2] / max(x['bb'][3], 1) for x in h]); f['asp_cv'] = float(np.std(np.log(asp)))
    f['brd'] = int(any(x['brd'] for x in h))
    st = [(x['fu'] * x['k'], x['fv'] * x['k']) for x in h[1:] if x['k'] > 0]
    if st:
        s = np.array(st); L = np.linalg.norm(s, axis=1)
        f['straight'] = float(np.linalg.norm(s.sum(0)) / max(L.sum(), 1e-6))
        sp = np.array([math.hypot(x['fu'], x['fv']) for x in h[1:] if x['k'] > 0])
        f['sp_cv'] = float(sp.std() / max(sp.mean(), 1e-6))
        f['jump'] = float(L.max() / max(np.median(L), 1e-6))
    rot = [x['rot'] for x in h if x.get('rot') is not None]
    if rot: f['rot_mean'] = float(np.mean(rot)); f['rot_max'] = float(np.max(rot))
    ft = [x['ft'] for x in h if 'ft' in x]
    if len(ft) >= 2:
        F = np.array(ft); f['wtrv'] = float(np.linalg.norm(F[-1] - F[0])); f['wspread'] = float(np.max(np.linalg.norm(F - np.median(F, 0), axis=1)))
        fd = [x['fd'] for x in h if 'fd' in x]; f['fd'] = float(np.median(fd))
        f['wspeed'] = f['wtrv'] / max(f['span'] * 2 / 15.0, 1e-3)
        f['wtrv_rel'] = f['wtrv'] / max(f['fd'], 0.2)
    az = [x['az'] for x in h if 'az' in x]
    if len(az) >= 2:
        d = az[-1] - az[0]; d = (d + math.pi) % (2 * math.pi) - math.pi; f['daz'] = abs(math.degrees(d))
        Cs = np.array([x['C'] for x in h if 'C' in x]); f['cam_trv'] = float(np.linalg.norm(Cs[-1] - Cs[0]))
    f['mem'] = c['mem']
    if c.get('smem') is not None: f['smem'] = c['smem']
    # truth (diagnostic only)
    f['T_vis'] = int(vis); f['T_dist'] = float(Z['dist'][i]); f['T_speed'] = float(Z['speed'][i])
    cu, cv = h[-1]['cu'], h[-1]['cv']
    if vis and np.isfinite(Z['x0'][i]):
        dx = max(Z['x0'][i] - cu, 0, cu - Z['x1'][i]); dy = max(Z['y0'][i] - cv, 0, cv - Z['y1'][i]); f['T_pxd'] = float(math.hypot(dx, dy))
        f['T_near'] = int(f['T_pxd'] < 40); f['T_below'] = int(f['T_pxd'] < 80 and cv > Z['y1'][i] - 10)
    return f


def auc(r, w, wr=None, ww=None):
    r = np.asarray(r, float); w = np.asarray(w, float)
    if len(r) == 0 or len(w) == 0: return float('nan')
    wr = np.ones(len(r)) if wr is None else np.asarray(wr, float); ww = np.ones(len(w)) if ww is None else np.asarray(ww, float)
    s = 0.0
    for x, a in zip(r, wr): s += a * (ww[w < x].sum() + 0.5 * ww[w == x].sum())
    return s / (wr.sum() * ww.sum())


if __name__ == '__main__':
    out = []; nf = 0; nacc = 0; kinds = {}
    for tag in TAGS:
        rows = [json.loads(l) for l in open(f'{T28}/out/{tag}.trk_rp_{suf}.jsonl')]
        fz = np.load(f'{SC}/frames_{tag}_rp_{suf}_v19.npz'); trk, on = fz['trk'], fz['on']
        Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}
        S = segs(rows, trk, on)
        for k_, v_ in S.items(): d = kinds.setdefault(v_[0], [0, 0, 0]); d[0] += 1; d[1] += int(not v_[2]); d[2] += v_[3] if not v_[2] else 0
        for l in open(f'{T28}/out/{tag}.ch_rp_{suf}.jsonl'):
            c = json.loads(l); i = c['i']; nf += 1
            s = S.get(i)
            if s is None or s[0] != 'chain': continue
            nacc += 1
            tr = rows[i]['tr']; t1 = int(isinstance(tr, list) and len(tr) >= 3 and tr[2] == 1)
            f = feats(c, Z, i, bool(fz['vis'][i]))
            src_right = None
            if c.get('msrc') is not None:
                for b in sorted(S):
                    if b <= c['msrc'] <= S[b][1]: src_right = int(S[b][2])
            out.append(dict(tag=tag, i=i, right=int(s[2]), W=s[3], ON=s[4], len=s[1] - i + 1, t1=t1, msrc_right=src_right, f=f,
                            cu=c['h'][-1]['cu'], cv=c['h'][-1]['cv'], bb=c['h'][-1]['bb']))
    json.dump(out, open(f'{T28}/res/ch28_{suf}.json', 'w'))
    print('births by kind (locks, wrong-born, W wrong-born):', {k: v for k, v in sorted(kinds.items(), key=lambda x: -x[1][2])})
    R = [o for o in out if o['right']]; Wr = [o for o in out if not o['right']]
    print(f'chain forces logged {nf}, accepted (births) {nacc}: right {len(R)} (ON {sum(o["ON"] for o in R)}), wrong {len(Wr)} (W {sum(o["W"] for o in Wr)})')
    print(f'trusted at once: right {sum(o["t1"] for o in R)}/{len(R)}, wrong {sum(o["t1"] for o in Wr)}/{len(Wr)} (W {sum(o["W"] for o in Wr if o["t1"])})')
    print(f'target visible at birth: right {sum(o["f"]["T_vis"] for o in R)}, wrong {sum(o["f"]["T_vis"] for o in Wr)} (W {sum(o["W"] for o in Wr if o["f"]["T_vis"])})')
    nw = [o for o in Wr if o['f'].get('T_near')]; bw = [o for o in Wr if o['f'].get('T_below')]
    print(f'wrong near target (<40 px of truth box): {len(nw)} (W {sum(o["W"] for o in nw)}); below/at target foot (<80 px, under box bottom): {len(bw)} (W {sum(o["W"] for o in bw)})')
    print(f'wrong with memory present: {sum(o["f"]["mem"] for o in Wr)}; right with memory {sum(o["f"]["mem"] for o in R)}')
    keys = sorted({k for o in out for k in o['f']})
    print(f'{"cue":12s} {"n_r":>4s} {"n_w":>4s} {"med_r":>8s} {"med_w":>8s} {"AUC":>6s} {"AUCfw":>6s}')
    for k in keys:
        r = [o['f'][k] for o in R if k in o['f']]; w = [o['f'][k] for o in Wr if k in o['f']]
        wr = [o['ON'] for o in R if k in o['f']]; ww = [o['W'] for o in Wr if k in o['f']]
        if not r or not w: continue
        print(f'{k:12s} {len(r):4d} {len(w):4d} {np.median(r):8.3f} {np.median(w):8.3f} {auc(r, w):6.2f} {auc(r, w, wr, ww) if sum(wr) and sum(ww) else float("nan"):6.2f}')
