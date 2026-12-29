"""t7g/fix_g.py: the T7g fix applied to the net output before the tracker (FIX=0: unchanged).
FIX=epi:STAT:TAU  - every net blob (8-connected, as the tracker's) that does not touch the current target (object mask
dilated 25 px) must hold parallax-test evidence: STAT (mean / p90) over the blob of the epi score x min(confidence, 1)
>= TAU, else it is removed from the mask (so it can neither start a lock nor be switched to; the lock's own blobs are
never touched).
T9 F1: FIX=epi:STAT:TAU:touch=T (optionally ':touch=Tb' = only while the object mask's box touches the image border,
within 2 px): blobs touching the target are gated too with T, unless they are the target's own blob (overlap with the
undilated object mask >= 50 % of the blob's area or of the object mask's area). Same decisions as vcore epi_gate_t."""
import numpy as np, cv2


class Fix:
    def __init__(self, mode):
        self.mode = mode; self.last = None
        if mode.startswith('epi:'):
            a = mode.split(':'); self.stat, self.tau = a[1], float(a[2]); self.touch = None; self.border = False
            if len(a) > 3:
                assert a[3].startswith('touch='), mode
                t = a[3][6:]; self.border = t.endswith('b'); self.touch = float(t.rstrip('b'))

    def __call__(self, no, ep, trk):
        self.last = None
        if self.mode == '0':
            return no
        m = (no['mask'] > 0).astype(np.uint8)
        nl, lab = cv2.connectedComponents(m, connectivity=8)
        if nl <= 1:
            return no
        s = np.expm1(ep[..., 0] * 4.0); c = np.expm1(ep[..., 1] * 4.0)
        sc = cv2.resize((s * np.minimum(c, 1.0)).astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
        om = trk.object_mask if trk.tracking else None
        keep_lab = set()
        if om is not None and om.any():
            od = cv2.dilate((om > 0).astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
            keep_lab = set(np.unique(lab[od & (lab > 0)]).tolist())
        tau_l = {}
        if self.touch is not None and om is not None and om.any():
            ys, xs = np.nonzero(om); H, W = m.shape
            onb = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2
            if not self.border or onb:
                omb = om > 0; oa = int(omb.sum())
                for l in list(keep_lab):
                    it = int((omb & (lab == l)).sum()); a = int((lab == l).sum())
                    if 2 * it < a and 2 * it < oa:
                        keep_lab.discard(l); tau_l[l] = self.touch
        drop = []
        for l in range(1, nl):
            if l in keep_lab:
                continue
            v = sc[lab == l]
            st = v.mean() if self.stat == 'mean' else np.percentile(v, 90)
            if st < tau_l.get(l, self.tau):
                drop.append(l)
        if drop:
            no = dict(no); mm = no['mask'].copy(); mm[np.isin(lab, drop)] = 0; no['mask'] = mm
        self.last = [nl - 1, len(drop)]
        return no
