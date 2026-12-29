"""t43b/draw43b.py SET NPZ VARIANT_INDEX SETTING K: pictures of the remaining rel43b errors on twin slow frames (w < 30):
wrong-lock 'move' and right-lock 'still' (one frame per lock id and class, most frames first, K each).
Picture: left original | right result: green truth, red lock box, blue lock mask outline; candidate pieces magenta = consistent
mover (>= 2 lags same sign), yellow = moved at one lag only, cyan = tested and still; ring (surroundings) edge pixels grey.
SETTING = 'K:V;K:V' verdict / evidence overrides of rel43b.RP. Out draw/{wmove,rstill}_TAG_fI_VTAG.jpg (never overwritten)."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t43'); sys.path.insert(0, f'{N}/t43b'); sys.path.insert(0, f'{N}/t38')
import ana43 as A, rel43b as RL, tune43b as TU
from truth38 import truth_v38
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
S, F, VI, SETTING, KK = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
VT = sys.argv[6] if len(sys.argv) > 6 else 'v1'
p = dict(RL.RP)
for x in filter(None, SETTING.split(';')):
    k, v = x.split(':'); p[k] = type(RL.RP[k])(float(v))
z = np.load(F); X = z['X']; names = list(z['names']); off = 7 + VI * (3 + RL.NV)
V = X[:, off + 3: off + 3 + RL.NV]; vr = TU.verdict_vec(V, p)
tags = A.tags(S); out = []
for kind, c, v in (('wmove', 0, 1), ('rstill', 1, 2)):
    sel = np.nonzero((X[:, 2] == c) & (X[:, 3] < 30) & (vr == v))[0]
    cand = {}
    for r in sel:
        tag = names[int(X[r, 0])]; i = int(X[r, 1])
        cand.setdefault((tag, i // 150), []).append(i)   # ~10 s windows instead of lock ids (cheap)
    for (tag, _w), fr in sorted(cand.items(), key=lambda q: -len(q[1]))[:KK]:
        i = fr[len(fr) // 2]
        path = f'{N}/t43b/draw/{kind}_{tag}_f{i}_{VT}.jpg'
        if os.path.exists(path): out.append(path + ' (exists)'); continue
        rows = [json.loads(l) for l in open(f'{N}/t43b/out/{tag}.trk_rp_lg.jsonl')]
        zm = np.load(f'{N}/t43b/out/{tag}.emask_lg.npz'); mi = dict(zip(zm['i'].tolist(), zm['m']))
        rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); R, C, st = rs['Rr_cv'], rs['Cr'], rs['sim_t']
        E = RL.RelMotion(K); E.debug = True
        for j in range(i - 16, i + 1):
            bgr = cv2.imread(f'{N}/t9/runs/{tag}_frames/{j:06d}.jpg')
            E.push(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), st[j], False, R[j].T @ R[j - 1], R[j].T @ (C[j - 1] - C[j]))
            if j < i: E.commit()
        bb = rows[i]['bb']; fd = E.foot_depth(0.5 * (bb[0] + bb[2]), bb[3], R[i].T @ np.array([0, 0, -1.0]), float(C[i][2]))
        zmin = max(0.25, 0.7 * fd) if fd is not None else 0.5
        om = np.unpackbits(mi[i])[:57600].reshape(320, 180).astype(bool)
        ev = E.evidence_rel(om, zmin, p); vv = RL.verdict_rel(ev, fd, p)
        Z = {k: v for k, v in np.load(f'{N}/t38/truth/{tag}.truth38.npz').items() if v.ndim}
        Tm = truth_v38(bgr, Z, i)[0] if Z['inview'][i] > 0 else None
        res = (bgr * 0.55).astype(np.uint8)
        if Tm is not None:
            cs, _ = cv2.findContours(Tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(res, cs, -1, (0, 255, 0), 2)
        cv2.rectangle(res, (bb[0], bb[1]), (bb[2], bb[3]), (0, 0, 255), 2)
        m2 = cv2.resize(om.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(res, cs, -1, (255, 128, 0), 1)
        d = getattr(E, 'dbg', None)
        if d is not None:
            for y, x in zip(d['yr'], d['xr']): cv2.rectangle(res, (2 * x, 2 * y), (2 * x + 1, 2 * y + 1), (170, 170, 170), -1)
            one = d['mv'].any(0) & ~d['cons']
            for k_, col in ((d['okany'] & ~d['mv'].any(0), (255, 255, 0)), (one, (0, 255, 255)), (d['cons'], (255, 0, 255))):
                s_ = k_[d['pid']]
                for y, x in zip(d['yy'][s_], d['xx'][s_]): cv2.rectangle(res, (2 * x, 2 * y), (2 * x + 1, 2 * y + 1), col, -1)
        img = np.concatenate([bgr, res], 1)
        lg = ' '.join('-' if x is None else ('noref' if x[0] == 'noref' else f'{x[2]}m/{x[3]}s') for x in (ev.get('lags') or []))
        lines = [f'{tag} f{i} {"WRONG lock" if kind == "wmove" else "RIGHT lock"} judged {vv[0] or "cannot tell"} {vv[1] or ""}; turn {E.w:.0f} deg/s; {len(fr)} such frames near',
                 f'lags 1,2,5,10,15 moving/still pieces: {lg}; consistent {ev.get("cons")}',
                 'green truth, red lock box, blue mask; magenta consistent mover, yellow one lag, cyan still, grey surroundings']
        for k_, l in enumerate(lines): cv2.putText(img, l[:110], (4, 14 + 14 * k_), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88]); out.append(f'{path} ({len(fr)} frames)')
print('\n'.join(out))
