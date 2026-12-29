"""t13b/eval_pr.py NET TAG [TAG ...]: T13b per-frame precision / recall of the motion net on held-out twin recordings, at the
net's own operating point (Runner mask, the tracker's input). Fixed frame sample per recording (rng 5, same for every net):
up to 120 'moving' (box >= 40 px T7v truth, >= 0.05 m/s), 60 'still' (box visible, < 0.02 m/s), 60 'none' (box < 10 px);
cannot-tell frames skipped. Per frame: rec = share of truth box pixels flagged; det = rec >= 10 %; blobs = connected
components of the mask >= 64 px (full size); a blob is TRUE if >= 20 % of it lies on the box dilated 10 px, else FALSE;
pixel precision = flagged on dilated box / flagged. Epi history as t7t/twin_eval7t (true camera steps).
Out: t13b/res/pr_NET_TAG.json + one summary line per recording."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import twinio13c as T
import epi_cue as EC
import torch; torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '3')))
from motion_net import Runner
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e/res'; os.makedirs(OUT, exist_ok=True)


def frames(tag):
    F, Z, pose, ok = T.setup(tag)
    ok2 = ok & np.r_[False, ok[:-1]]
    rng = np.random.default_rng(5); sp = Z['speed']
    sets = {'moving': np.nonzero(ok2 & (Z['npx_v'] >= 40) & (sp >= 0.05) & (Z['amb'] == 0))[0],
            'still': np.nonzero(ok2 & (Z['npx_v'] >= 40) & (sp < 0.02) & (Z['amb'] == 0))[0],
            'none': np.nonzero(ok2 & (Z['npx'] < 10))[0]}
    cap = dict(moving=120, still=60, none=60)
    return F, Z, pose, {k: np.sort(rng.choice(v, min(cap[k], len(v)), replace=False)) for k, v in sets.items()}


def run_frame(net, F, Z, pose, i):
    rd = lambda j: cv2.cvtColor(cv2.imread(F['path'][j]), cv2.COLOR_BGR2RGB)
    bgr = cv2.imread(F['path'][i]); a = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); b = rd(i - 1)
    rel, stp, nrm, hgt = T.cam_step(pose, i, i - 1)
    past = mid = None
    if getattr(net, 'epi', False):
        js = [i]
        while len(js) <= EC.LONG_CAP and js[-1] > 0 and F['sim_t'][js[-1]] - F['sim_t'][js[-1] - 1] < 0.1: js.append(js[-1] - 1)
        js = js[::-1]
        frs = [b if j == i - 1 else (a if j == i else rd(j)) for j in js]
        P_ = [pose(j) for j in js]
        stp_ = [None] + [(P_[q][0].T @ P_[q - 1][0], P_[q][0].T @ (P_[q - 1][1] - P_[q][1])) for q in range(1, len(js))]
        flo = [(Pq[0].T @ np.array([0, 0, -1.0]), float(Pq[1][2])) for Pq in P_]
        if len(js) >= 3: _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(frs, stp_, flo)
    o = net(a, b, rel, stp, nrm, hgt, T.K_FULL, past, mid); m = o['mask'] > 0
    tm, amb = T.truth(bgr, Z, i)
    return m, tm, amb, o['q_lo']


def ap(hp, hn):
    """pixel AP (q_lo, moving-box pixels vs background outside the box + 40 px) and recall at pooled background FP 1 %."""
    tp = np.cumsum(hp[::-1]); fp = np.cumsum(hn[::-1]); rec = tp / max(tp[-1], 1); prec = tp / np.maximum(tp + fp, 1)
    a = float(np.sum(np.diff(np.r_[0, rec]) * prec)); fpr = fp / max(fp[-1], 1)
    return a, float(rec[np.searchsorted(fpr, 0.01, side='right') - 1]) if (fpr <= 0.01).any() else 0.0


def score(m, tm):
    near = cv2.dilate(tm.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    tb = fb = 0
    for k in range(1, n):
        if st[k, 4] < 64: continue
        if (near & (lab == k)).sum() >= 0.2 * st[k, 4]: tb += 1
        else: fb += 1
    rec = float(m[tm].mean()) if tm.any() else None
    prec = float((m & near).sum() / m.sum()) if m.sum() else None
    return rec, prec, tb, fb


if __name__ == '__main__':
    name = sys.argv[1]; net = Runner(name)
    for tag in sys.argv[2:]:
        pth = f'{OUT}/pr_{name}_{tag}.json'
        if os.path.exists(pth): print('have', pth); continue
        F, Z, pose, S = frames(tag); res = {}; HP = np.zeros(1000); HN = np.zeros(1000)
        for k, idx in S.items():
            rows = []
            for i in idx:
                m, tm, amb, q = run_frame(net, F, Z, pose, i)
                if amb: continue
                rows.append([int(i), *score(m, tm)])
                h, w = q.shape
                pos = cv2.resize(tm.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5
                neg = ~(cv2.resize(cv2.dilate(tm.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0)
                if k == 'moving': HP[:] += np.histogram(q[pos], 1000, (0, 1))[0]
                if k != 'still': HN[:] += np.histogram(q[neg], 1000, (0, 1))[0]
            res[k] = rows
        res['hp'], res['hn'] = HP.tolist(), HN.tolist()
        json.dump(res, open(pth, 'w'))
        mv = res['moving']; r = np.array([x[1] for x in mv if x[1] is not None])
        allr = res['moving'] + res['still'] + res['none']
        print(name, tag, 'n', {k: len(v) for k, v in res.items()}, 'mov rec %.3f det %.1f%%' % (r.mean(), 100 * (r >= 0.1).mean()),
              'prec(mov) %.3f' % np.mean([x[2] for x in mv if x[2] is not None] or [np.nan]),
              'falseblob/frame %.2f' % np.mean([x[4] for x in allr]), 'frames w/ false blob %.1f%%' % (100 * np.mean([x[4] > 0 for x in allr])),
              'still det %.1f%%' % (100 * np.mean([(x[1] or 0) >= 0.1 for x in res['still']] or [np.nan])), 'AP %.3f rec@FP1%% %.3f' % ap(HP, HN), flush=True)
