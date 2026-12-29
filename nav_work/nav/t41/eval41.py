"""t41/eval41.py: score T41 labels vs truth (definitions in t41/HANDOFF.md). Twin: eval41.py twin OUTDIR TAG... ; per-frame record
res/ev_<variant>_TAG.npz; summary() pools. Also the c3m3 baseline on the same frames."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t38', 't7', 'g7', 't36', 't18', 't41'): sys.path.insert(0, f'{N}/{p}')
from truth38 import truth_v38
import fair36 as F36

NEW = [f't9n{a}_l_s{s}' for a in ('b', 'f1', 'f2', 'f12') for s in (37, 39, 42)]
OLD = [f't9{a}_l_s{s}' for a in ('b', 'f1', 'f2', 'f12') for s in (37, 39, 42)]


def unpack(a, H, W):
    return np.unpackbits(a)[:H * W].reshape(H, W).astype(bool)


def anchor(m):
    ys, xs = np.nonzero(m); cy, cx = ys.mean(), xs.mean(); k = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)
    return xs[k], ys[k]


def judge(L, Tm, bb):
    """L, Tm full-res bool; bb truth bbox (x0,y0,x1,y1) -> (right_pt, right_mask, iou)"""
    u, v = anchor(L)
    if Tm is None or not Tm.any(): return False, False, 0.0
    x0, x1 = int(max(0, u - 25)), int(min(Tm.shape[1], u + 26)); y0, y1 = int(max(0, v - 25)), int(min(Tm.shape[0], v + 26))
    rp = bool(Tm[y0:y1, x0:x1].any()) and (bb[0] - 60 <= u <= bb[2] + 60) and (bb[1] - 60 <= v <= bb[3] + 60)
    Td = cv2.dilate(Tm.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    rm = (L & Td).sum() >= 0.5 * L.sum()
    iou = (L & Tm).sum() / max(1, (L | Tm).sum())
    return rp, bool(rm), float(iou)


def eval_twin(tag, labfile, outfile, draw_dir=None, nmax_draw=0):
    z = dict(np.load(labfile)); st = z['state']; H, W = int(z['H']), int(z['W']); rate = z['rate']; n = len(st)
    mt = {int(t): k for k, t in enumerate(z['mt'])}
    Z = {k: v[:n] for k, v in np.load(f'{N}/t38/truth/{tag}.truth38.npz').items() if v.ndim}
    unk = (Z['inview'] > 0) & ((Z['amb'] > 0) | (Z.get('unk38', np.zeros(n)) > 0))
    vis = (Z['inview'] > 0) & (Z['npx_v'] >= 40) & ~unk
    k3, fk, fk2, mov = F36.masks(vis, Z['speed'])
    still = np.zeros(n); cc = 0
    for i in range(n): cc = cc + 1 if Z['speed'][i] <= 0.1 else 0; still[i] = cc / 15.0
    rp = np.zeros(n, bool); rm = np.zeros(n, bool); iou = np.zeros(n); lab = np.isin(st, (1, 2))
    tiou = np.zeros(n)   # IoU on eligible frames
    nd = 0
    for i in np.nonzero(lab | (k3 & (rate < 60)))[0]:
        if unk[i] and not lab[i]: continue
        bgr = None; Tm = None
        if Z['inview'][i] > 0 and Z['npx_v'][i] > 0:
            bgr = cv2.imread(f'{N}/t9/runs/{tag}_frames/{i:06d}.jpg'); Tm = truth_v38(bgr, Z, i)[0]
        if lab[i]:
            L = cv2.resize(unpack(z['mk'][mt[i]], H, W).astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) > 0
            bb = (Z['x0'][i], Z['y0'][i], Z['x1'][i], Z['y1'][i])
            rp[i], rm[i], iou[i] = judge(L, Tm, bb)
            if draw_dir and nd < nmax_draw and not rp[i] and not unk[i] and i % 7 == 0:
                bgr = bgr if bgr is not None else cv2.imread(f'{N}/t9/runs/{tag}_frames/{i:06d}.jpg')
                draw(bgr, Tm, L, f'{draw_dir}/wrong_{tag}_f{i}.jpg', f'{tag} f{i} st{st[i]} turn{rate[i]:.0f} d{Z["dist"][i]:.1f}'); nd += 1
    T = dict(state=st, rate=rate, unk=unk, vis=vis, k3=k3, fk=fk, mov=mov, still=still, rp=rp, rm=rm, iou=iou)
    # c3m3 baseline
    f = f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz'
    if os.path.exists(f):
        Q = np.load(f); T['c_trk'] = Q['trk'][:n]; T['c_on'] = Q['on'][:n]
    np.savez_compressed(outfile, **T)
    return T


def draw(bgr, Tm, L, path, txt, extra=None):
    o = bgr.copy()
    if Tm is not None:
        cs, _ = cv2.findContours(Tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cs, -1, (0, 255, 0), 2)
    if L is not None:
        cs, _ = cv2.findContours(L.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cs, -1, (0, 0, 255), 2)
    ims = [bgr, o] + ([extra] if extra is not None else [])
    im = np.hstack(ims); cv2.putText(im, txt, (5, 18), 0, 0.5, (255, 255, 255), 2); cv2.putText(im, txt, (5, 18), 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, im)


def summarize(T_list, band, who='lab'):
    """pooled metrics for frames with rate < band, truth-known"""
    a = dict(lab=0, wrong=0, wrong_m=0, ct=0, sc=0, k3=0, k3r=0, fk=0, fkr=0, mv=0, mvr=0, st3=0, st3r=0, iou_r=[], iou_e=[])
    per = []
    for T in T_list:
        m = (T['rate'] < band) & ~T['unk']
        if who == 'lab':
            lab = np.isin(T['state'], (1, 2)) & m; right = T['rp']; ct = (T['state'] == 3) & m
        else:
            lab = T['c_trk'] & m; right = T['c_on']; ct = np.zeros_like(lab)
        a['lab'] += lab.sum(); a['wrong'] += (lab & ~right).sum(); a['ct'] += ct.sum(); a['sc'] += m.sum()
        if who == 'lab': a['wrong_m'] += (lab & ~T['rm']).sum(); a['iou_r'] += list(T['iou'][lab & right])
        k3 = T['k3'] & m; fk = T['fk'] & m; mv = k3 & T['mov']; s3 = k3 & ~T['mov']
        a['k3'] += k3.sum(); a['k3r'] += (k3 & lab & right).sum(); a['fk'] += fk.sum(); a['fkr'] += (fk & lab & right).sum()
        a['mv'] += mv.sum(); a['mvr'] += (mv & lab & right).sum(); a['st3'] += s3.sum(); a['st3r'] += (s3 & lab & right).sum()
        if who == 'lab': a['iou_e'] += list(np.where(lab & right, T['iou'], 0)[k3])
        per.append(100 * (lab & ~right).sum() / max(1, lab.sum()))
    pc = lambda x, y: 100.0 * x / max(1, y)
    r = dict(labelled=int(a['lab']), wrong=pc(a['wrong'], a['lab']), wrong_rec_mean=float(np.mean(per)), k3=pc(a['k3r'], a['k3']),
             fk=pc(a['fkr'], a['fk']), moving=pc(a['mvr'], a['mv']), stopped3=pc(a['st3r'], a['st3']), n_k3=int(a['k3']), n_scored=int(a['sc']))
    if who == 'lab':
        r.update(wrong_mask=pc(a['wrong_m'], a['lab']), iou_right=float(np.mean(a['iou_r'])) if a['iou_r'] else 0.0,
                 iou_elig=float(np.mean(a['iou_e'])) if a['iou_e'] else 0.0, cannot=pc(a['ct'], a['sc']))
    return r


def table(name, T_list):
    lines = []
    for band in (30, 60):
        for who in ('lab', 'c3m3'):
            if who == 'c3m3' and 'c_trk' not in T_list[0]: continue
            r = summarize(T_list, band, who)
            lines.append(f'{name} <{band} {who:5s} wrong {r["wrong"]:5.1f}% (rec-mean {r["wrong_rec_mean"]:5.1f}'
                         + (f', mask-rule {r["wrong_mask"]:5.1f}' if who == 'lab' else '') + f') of {r["labelled"]} | k3 {r["k3"]:5.1f} fk {r["fk"]:5.1f} '
                         f'mov {r["moving"]:5.1f} stop<3 {r["stopped3"]:5.1f} (n k3 {r["n_k3"]})'
                         + (f' | IoU right {r["iou_right"]:.2f} elig {r["iou_elig"]:.2f} | cannot {r["cannot"]:4.1f}%' if who == 'lab' else ''))
    return lines


if __name__ == '__main__':
    var, outd = sys.argv[1], sys.argv[2]; tags = sys.argv[3:]
    Ts = []
    for tag in tags:
        f = f'{N}/t41/res/ev_{var}_{tag}.npz'
        if os.path.exists(f) and not os.environ.get('REDO'):
            Ts.append(dict(np.load(f))); continue
        dd = f'{N}/t41/draw/{var}'; os.makedirs(dd, exist_ok=True)
        Ts.append(eval_twin(tag, f'{outd}/{tag}.lab.npz', f, dd, int(os.environ.get('NDRAW', '6'))))
    print('\n'.join(table(var, Ts)))


def sim_dirs():
    return ('t31/sc', 't34/sc', 't35/sc', 't31b/sc')


def eval_sim(seq, labfile, outfile, draw_dir=None, nmax_draw=0):
    sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, f'{N}/t34'); import sim31, sim34  # noqa
    z = dict(np.load(labfile)); st = z['state']; H, W = int(z['H']), int(z['W']); rate = z['rate']; n = len(st)
    mt = {int(t): k for k, t in enumerate(z['mt'])}
    k = seq.replace('/', '__'); TT = np.load(f'{N}/t36/res/simtruth36.npz')
    sp, still, unk, fps = TT[f'{k}|speed'][:n], TT[f'{k}|still'][:n], TT[f'{k}|unk'][:n].astype(bool), float(TT[f'{k}|fps'])
    C = None
    for d in sim_dirs():
        f = f'{N}/{d}/{k}_S_c3m3.npz'
        if os.path.exists(f): C = np.load(f); break
    tr = sim31.truth(seq); mv = tr['mv']
    vis = C['vis'][:n].astype(bool) if C is not None else np.array([m.sum() >= 40 for m in mv]) & ~unk
    k3, fk, fk2, mov = F36.masks(vis, sp, fps, still, unk)
    rp = np.zeros(n, bool); rm = np.zeros(n, bool); iou = np.zeros(n); lab = np.isin(st, (1, 2)); nd = 0
    for i in np.nonzero(lab)[0]:
        if unk[i]: continue
        Tm = np.asarray(mv[i], bool)
        L = cv2.resize(unpack(z['mk'][mt[i]], H, W).astype(np.uint8), (Tm.shape[1], Tm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        u, v = anchor(L)
        rp[i] = bool(Tm[max(0, v - 25):v + 26, max(0, u - 25):u + 26].any())
        Td = cv2.dilate(Tm.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        rm[i] = (L & Td).sum() >= 0.5 * L.sum(); iou[i] = (L & Tm).sum() / max(1, (L | Tm).sum())
        if draw_dir and nd < nmax_draw and not rp[i]:
            import lab41
            src = draw_src(seq); draw(src.bgr(i), Tm, L, f'{draw_dir}/wrong_{k}_f{i}.jpg', f'{seq} f{i} st{st[i]} turn{rate[i]:.0f}'); nd += 1
    T = dict(state=st, rate=rate, unk=unk, vis=vis, k3=k3, fk=fk, mov=mov, still=still, rp=rp, rm=rm, iou=iou)
    if C is not None: T['c_trk'] = C['trk'][:n].astype(bool); T['c_on'] = C['on'][:n].astype(bool)
    np.savez_compressed(outfile, **T)
    return T


_SRC = {}
def draw_src(seq):
    import lab41
    if seq not in _SRC: _SRC.clear(); _SRC[seq] = lab41.SimSrc(seq)
    return _SRC[seq]
