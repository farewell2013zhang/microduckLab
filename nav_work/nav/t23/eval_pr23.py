"""t23/eval_pr23.py NET TAG [TAG ...]: t13e/eval_pr.py for T23 prior nets - the same fixed frame sample and scoring per recording,
but a prior net runs over the WHOLE recording in sequence with its own prior (two chains, net frame every 2nd camera frame, as h2:
frame i's prior = chain (i % 2)'s output at i-2 carried by the composed true camera steps; zero at the start and after any broken
step). Plain nets: only the sampled frames (= eval_pr.py; checked equal). Epi history and truth as eval_pr. Out t23/res/pr_NET_TAG.json."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23')
import eval_pr as EP
from eval_pr import T, EC, frames, ap, score
import torch
import prior23 as P, prior_rt as PR
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23/res'
IMC = {}


class Seq:
    """frame i's net output with the prior chain (prior nets)."""
    def __init__(self, net, F, pose, ok):
        self.net, self.F, self.pose, self.ok = net, F, pose, ok; self.chain = {0: None, 1: None}; self.H = {}
        h, w = net.meta['h'], net.meta['w']; self.Kn = T.K_FULL.copy(); self.Kn[:2] *= w / 640.0

    def hstep(self, i):
        if i not in self.H:
            if not self.ok[i]: self.H[i] = None
            else:
                rel, stp, nrm, hgt = T.cam_step(self.pose, i, i - 1); self.H[i] = P.hom(rel, stp, nrm, hgt, self.Kn)
        return self.H[i]


def run_frame_p(net, F, Z, pose, i, prior):
    """eval_pr.run_frame with a prior channel; returns also p1."""
    def rd(j):
        if j not in IMC:
            if len(IMC) > 12: [IMC.pop(k) for k in sorted(IMC)[:-8]]
            IMC[j] = cv2.imread(F['path'][j])
        return cv2.cvtColor(IMC[j], cv2.COLOR_BGR2RGB)
    bgr = rd(i)[..., ::-1].copy(); a = rd(i); b = rd(i - 1)
    rel, stp, nrm, hgt = T.cam_step(pose, i, i - 1)
    js = [i]
    while len(js) <= EC.LONG_CAP and js[-1] > 0 and F['sim_t'][js[-1]] - F['sim_t'][js[-1] - 1] < 0.1: js.append(js[-1] - 1)
    js = js[::-1]
    frs = [b if j == i - 1 else (a if j == i else rd(j)) for j in js]
    P_ = [pose(j) for j in js]
    stp_ = [None] + [(P_[q][0].T @ P_[q - 1][0], P_[q][0].T @ (P_[q - 1][1] - P_[q][1])) for q in range(1, len(js))]
    flo = [(Pq[0].T @ np.array([0, 0, -1.0]), float(Pq[1][2])) for Pq in P_]
    past = mid = None
    if len(js) >= 3: _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(frs, stp_, flo)
    # = motion_net.Runner.__call__ with the prior appended to the epi channels
    import motion_net as MN
    h, w = net.meta['h'], net.meta['w']; K = T.K_FULL.copy(); K[:2] *= w / a.shape[1]
    an = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA); bn = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)
    pc, valid = MN.carried(bn, rel, stp, nrm, hgt, K)
    rs = lambda q: None if q is None else (cv2.resize(q[0], (w, h), interpolation=cv2.INTER_AREA),) + tuple(q[1:])
    extra = EC.epi_channels(an, bn, rel, stp, nrm, hgt, K, rs(past), rs(mid))
    if PR.is_prior(net): extra = np.concatenate([extra, prior[..., None]], -1)
    with torch.no_grad(): outs = net.net(MN.inputs(an, pc, valid, False, extra))
    sm = torch.softmax(outs[0], 1)[0].numpy(); p = sm / net.cw[:, None, None]; p = p / p.sum(0, keepdims=True)
    light = 1.0 / (1.0 + np.exp(-(outs[1][0, 0].numpy() - np.log(net.pw))))
    mask, _ = MN.upsample_decision(p, light, (a.shape[1], a.shape[0]))
    tm, amb = T.truth(bgr, Z, i) if Z is not None else (None, None)
    return mask, tm, amb, sm[1].astype(np.float32), p[1].astype(np.float32)


if __name__ == '__main__':
    name = sys.argv[1]; net = PR.load_runner(name); isp = PR.is_prior(net)
    for tag in sys.argv[2:]:
        pth = f'{OUT}/pr_{name}_{tag}.json'
        if os.path.exists(pth): print('have', pth); continue
        F, Z, pose, S = frames(tag); _F, _Z, _pose, ok = T.setup(tag); IMC.clear()
        want = {int(i): k for k, idx in S.items() for i in idx}
        outs = {}
        if isp:
            sq = Seq(net, F, pose, ok); last = {0: None, 1: None}; first = min(want)
            for i in range(1, max(want) + 1):
                c = i % 2
                if not ok[i]: last[c] = None; continue
                if i < first - 200: continue   # (only before the first sampled frame: > 12 s of warm-up kept)
                H1, H2 = sq.hstep(i), sq.hstep(i - 1)
                pr = P.warp(last[c][1], H1 @ H2) if (last[c] is not None and last[c][0] == i - 2 and H1 is not None and H2 is not None) else np.zeros((net.meta['h'], net.meta['w']), np.float32)
                m, tm, amb, q, p1 = run_frame_p(net, F, Z if i in want else None, pose, i, pr)
                last[c] = (i, p1)
                if i in want: outs[i] = (m, tm, amb, q)
        res = {}; HP = np.zeros(1000); HN = np.zeros(1000)
        for k, idx in S.items():
            rows = []
            for i in idx:
                i = int(i)
                if isp:
                    if i not in outs: continue
                    m, tm, amb, q = outs[i]
                else:
                    m, tm, amb, q, _ = run_frame_p(net, F, Z, pose, i, None)
                if amb: continue
                rows.append([i, *score(m, tm)])
                h, w = q.shape
                pos = cv2.resize(tm.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5
                neg = ~(cv2.resize(cv2.dilate(tm.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0)
                if k == 'moving': HP[:] += np.histogram(q[pos], 1000, (0, 1))[0]
                if k != 'still': HN[:] += np.histogram(q[neg], 1000, (0, 1))[0]
            res[k] = rows
        res['hp'], res['hn'] = HP.tolist(), HN.tolist()
        json.dump(res, open(pth, 'w'))
        mv = res['moving']; r = np.array([x[1] for x in mv if x[1] is not None]); allr = res['moving'] + res['still'] + res['none']
        print(name, tag, 'n', {k: len(v) for k, v in res.items() if k not in ('hp', 'hn')}, 'mov rec %.3f det %.1f%%' % (r.mean(), 100 * (r >= 0.1).mean()),
              'falseblob/frame %.2f' % np.mean([x[4] for x in allr]), 'still det %.1f%%' % (100 * np.mean([(x[1] or 0) >= 0.1 for x in res['still']] or [np.nan])),
              'AP %.3f rec@FP1%% %.3f' % ap(HP, HN), flush=True)
