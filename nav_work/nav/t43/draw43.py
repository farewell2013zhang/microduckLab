"""t43/draw43.py SET BASE ARM [K]: error pictures for T43 (user rule: original | result).
(a) right locks lost: largest segments where BASE is on the target (fk frames) and ARM is not; (b) wrong locks kept: largest ARM segments
tracked but not on the target. Per picture: left original; middle result (truth green, ARM lock box red, BASE lock box thin orange, text);
right the colour edges tested for the ARM lock (or BASE lock in (a)) with their motion verdict at each lag 0.33 / 0.67 / 1 s merged
(magenta = moving after camera compensation, cyan = still, yellow = parallax-wide (cannot tell), grey = occluder / passing line), mask outline
blue. Mask = EMOMASK of the ARM run when saved for that frame, else the lock box (stated in the text). Out t43/draw/{lost,kept}_TAG_fI.jpg."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t43'); sys.path.insert(0, f'{N}/t38'); sys.path.insert(0, f'{N}/t36')
import emo43, ana43 as A, fair36 as F36
from truth38 import truth_v38
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])


def rows(tag, arm):
    d = 't28/out' if arm in ('c3c',) else 't43/out'
    return [json.loads(l) for l in open(f'{N}/{d}/{tag}.trk_rp_{arm}.jsonl')]


def segs(m):
    out = []; i = 0; n = len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]: j += 1
            out.append((i, j)); i = j
        else: i += 1
    return out


def edges_panel(tag, i, mask_full, zmin):
    rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); Rr, Cr = rs['Rr_cv'], rs['Cr']; st = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['sim_t']
    E = emo43.EdgeMotion(K); E.debug = True
    for j in range(max(1, i - 16), i + 1):
        bgr = cv2.imread(f'{N}/t9/runs/{tag}_frames/{j:06d}.jpg'); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rel = Rr[j].T @ Rr[j - 1]; stp = Rr[j].T @ (Cr[j - 1] - Cr[j])
        E.push(rgb, st[j], False, rel, stp)
        if j < i: E.commit()
    ev = E.evidence(mask_full, zmin)
    pan = (bgr * 0.4).astype(np.uint8); H, W = bgr.shape[:2]
    m2 = cv2.resize(mask_full.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(pan, cs, -1, (255, 128, 0), 1)
    txt = 'no edges'
    if ev is not None and ev.get('lags') and getattr(E, 'dbg', None):
        ya, xa, kinv = E.dpix; st_p = np.zeros(kinv.max() + 1, int)   # 4 moving > 3 still > 2 wide > 1 occluder
        for d in E.dbg:
            s_ = np.where(d['mov'] & ~d['pocc'], 4, np.where(d['stl'], 3, np.where(d['wide'], 2, np.where(d['ok'] & d['pocc'], 1, 0))))
            st_p = np.maximum(st_p, s_)
        col = {4: (255, 0, 255), 3: (255, 255, 0), 2: (0, 255, 255), 1: (150, 150, 150)}
        for k, c in col.items():
            sel = st_p[kinv] == k
            for y, x in zip(ya[sel], xa[sel]): cv2.rectangle(pan, (2 * x, 2 * y), (2 * x + 1, 2 * y + 1), c, -1)
        v, why = A.verdict(dict(ev=ev, fd=None))
        txt = f'verdict {v or "cannot tell"} {why or ""}; lags ' + ' '.join('-' if x is None else f'{x[5]}m/{x[6]}s' for x in ev['lags'])
    return pan, txt, ev


def picture(tag, i, kind, base_r, arm_r, mask_db, sc_b, sc_a, path):
    bgr = cv2.imread(f'{N}/t9/runs/{tag}_frames/{i:06d}.jpg')
    Z = {k: v for k, v in np.load(f'{N}/t38/truth/{tag}.truth38.npz').items() if v.ndim}
    Tm = truth_v38(bgr, Z, i)[0] if Z['inview'][i] > 0 else None
    res = bgr.copy()
    if Tm is not None:
        cs, _ = cv2.findContours(Tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(res, cs, -1, (0, 255, 0), 2)
    rb, ra = base_r[i], arm_r[i]
    if rb.get('bb'): b = rb['bb']; cv2.rectangle(res, (b[0], b[1]), (b[2], b[3]), (0, 165, 255), 1)
    if ra.get('bb') and ra['st'] == 'track': b = ra['bb']; cv2.rectangle(res, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 2)
    # mask for the edge panel
    src = ra if (kind == 'kept' or ra.get('bb')) else rb
    msk = None; mtxt = 'box'
    if mask_db is not None and src is ra:
        j = np.nonzero(mask_db['i'] == i)[0]
        if len(j): msk = np.unpackbits(mask_db['m'][j[0]])[:320 * 180].reshape(320, 180) > 0; mtxt = 'lock mask'
    if msk is None:
        b = src.get('bb') or [0, 0, 1, 1]; msk = np.zeros(bgr.shape[:2], bool); msk[b[1]:b[3] + 1, b[0]:b[2] + 1] = True
    pan, etxt, ev = edges_panel(tag, i, msk, 0.5)
    img = np.concatenate([bgr, res, pan], 1)
    lines = [f'{tag} f{i} {kind}: base {rb["st"]} id{rb.get("id")} arm {ra["st"]} id{ra.get("id")} | truth d {Z["dist"][i]:.1f} m v {Z["speed"][i]:.2f}',
             f'edges ({mtxt}): {etxt}', 'green truth, red arm lock, orange base lock; magenta moving, cyan still, yellow wide, grey occluder']
    for k, l in enumerate(lines): cv2.putText(img, l[:95], (4, 14 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    s, base, arm = sys.argv[1], sys.argv[2], sys.argv[3]; k = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    cand = {'lost': [], 'kept': []}
    for t in A.tags(s):
        zb = np.load(f'{N}/t28/sc/frames_{t}_rp_{base}_v38.npz'); za = np.load(f'{N}/t28/sc/frames_{t}_rp_{arm}_v38.npz')
        n = min(len(zb['on']), len(za['on'])); sp = np.load(f'{N}/t19/truth/{t}.truth19.npz')['speed'][:n]
        k3, fk, fk2, mov = F36.masks(zb['vis'][:n].astype(bool), sp)
        lost = zb['on'][:n].astype(bool) & fk & ~za['on'][:n].astype(bool)
        kept = za['trk'][:n].astype(bool) & ~za['on'][:n].astype(bool)
        for a, b in segs(lost): cand['lost'].append((b - a, t, (a + b) // 2))
        for a, b in segs(kept): cand['kept'].append((b - a, t, (a + b) // 2))
    os.makedirs(f'{N}/t43/draw', exist_ok=True); paths = []
    for kind in ('lost', 'kept'):
        for ln, t, i in sorted(cand[kind], reverse=True)[:k]:
            br, ar = rows(t, base), rows(t, arm)
            mf = f'{N}/t43/out/{t}.emask_{arm.replace("rp_", "")}.npz'
            mdb = dict(np.load(mf)) if os.path.exists(mf) else None
            p = f'{N}/t43/draw/{kind}_{t}_f{i}.jpg'; picture(t, i, kind, br, ar, mdb, None, None, p); paths.append(f'{p} ({ln} frames)')
    print('\n'.join(paths))


if __name__ == '__main__':
    main()
