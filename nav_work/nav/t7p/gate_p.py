"""t7p/gate_p.py: design 055 T7p - three online fixes around the vcore tracker, each behind its own env flag (all off =
the tracker exactly as T7o; the gate is never set, no drop is forced). Uses only what the robot has (camera pose from
robotd + odometry, the net mask, the epi channels); no truth.

STILLW=1  (fix 1, still test in the world): per lock (id) the samples (sim time, world ray of the lock point, floor point
          of the hint when there is one, mask half size, robot xy). Over the last STILLW_S (3.3 s, > the 3 s stopped-target
          hold) - spanned by the lock's samples (>= 90 %) - the lock is still when
            floor points in >= 60 % of the samples: their spread (max distance from the median) <= max(STILLW_M 0.2 m,
            0.08 x distance), else (floor unknown) the world-ray spread (max angle from the mean ray) <= STILLW_DEG (2 deg)
            and the robot moved <= STILLW_MOVE (0.25 m) (moving robot + no floor point = cannot tell = not still);
          and the size did not change (median half of the window's first vs last third: ratio <= STILLW_SIZE 1.3 or difference
          <= STILLW_SIZE_PX 6 px; growing / shrinking counts as motion, blob jitter of tiny blobs does not).
          Accumulates (no reset by 1 px jitter: the window test is on the spread, not on a per-frame step). A still lock is
          dropped (trk.force_drop 'w_still', counted as a still drop for follow) and its world ray banned for new locks for
          STILLW_BAN_S (10 s) within STILLW_BAN_DEG (5 deg). The 1 m / 1 min rule stays in vnav (FOLLOW_STAY).
SACC=1    (fix 2, saccadic suppression): camera angular speed from consecutive camera poses (robotd head attitude +
          odometry yaw); >= SACC_DPS (75 deg/s), and SACC_HOLD (0.3 s) after, no new lock / no switch (gate all zero);
          the current lock continues.
NM=1      (fix 3, consistent evidence): every net blob (8-connected, final mask) is chained in the world over the net
          frames: it continues the nearest blob of the latest of the previous NM_M-1 net frames whose world ray is within
          NM_DEG (6 deg) x frame gap + both blobs' angular radii. A blob may start a lock only when its chain has blobs in
          >= NM_N of the last NM_M net frames and >= NM_EK of them hold epi evidence (mean epi score x min(conf, 1) over
          the blob >= NM_EPI 0.1, the fix_g score).
"""
import os, math
from collections import deque
import numpy as np, cv2

g = lambda k, d: float(os.environ.get(k, d))


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


class Gate:
    def __init__(self, pix_dir, fpx):
        self.pix_dir = pix_dir; self.fpx = fpx
        self.stillw = os.environ.get('STILLW', '0') == '1'
        self.s_s, self.s_deg, self.s_m, self.s_move, self.s_size = g('STILLW_S', 3.3), g('STILLW_DEG', 2.0), g('STILLW_M', 0.2), g('STILLW_MOVE', 0.25), g('STILLW_SIZE', 1.3)
        self.s_size_px = g('STILLW_SIZE_PX', 6.0)
        self.ban_s, self.ban_deg = g('STILLW_BAN_S', 10.0), g('STILLW_BAN_DEG', 5.0)
        self.sacc = os.environ.get('SACC', '0') == '1'
        self.sacc_dps, self.sacc_hold = g('SACC_DPS', 75.0), g('SACC_HOLD', 0.3)
        self.nm = os.environ.get('NM', '0') == '1'
        self.nm_n, self.nm_m, self.nm_deg, self.nm_epi, self.nm_ek = int(g('NM_N', 3)), int(g('NM_M', 5)), g('NM_DEG', 6.0), g('NM_EPI', 0.1), int(g('NM_EK', 2))
        self.on = self.stillw or self.sacc or self.nm
        self.hist = deque(); self.hist_id = None
        self.bans = []          # (t, world ray)
        self.R_prev = None; self.t_prev = None; self.rate = 0.0; self.sacc_until = -1e9
        self.nf = 0; self.frames = deque()   # net frames: list of blobs (ray, rad, hits [net frame no.], epi_ok [net frame no.])
        self.last = {}; self.sdbg = None

    def cfg(self):
        return dict(STILLW=self.stillw, STILLW_S=self.s_s, STILLW_DEG=self.s_deg, STILLW_M=self.s_m, STILLW_MOVE=self.s_move, STILLW_SIZE=self.s_size, STILLW_SIZE_PX=self.s_size_px,
                    STILLW_BAN_S=self.ban_s, STILLW_BAN_DEG=self.ban_deg, SACC=self.sacc, SACC_DPS=self.sacc_dps, SACC_HOLD=self.sacc_hold,
                    NM=self.nm, NM_N=self.nm_n, NM_M=self.nm_m, NM_DEG=self.nm_deg, NM_EPI=self.nm_epi, NM_EK=self.nm_ek)

    # ---- every frame, before the tracker update: camera rate
    def pose(self, t, Rwc):
        if self.R_prev is not None and t is not None and self.t_prev is not None and 0 < t - self.t_prev < 0.3:
            c = (np.trace(self.R_prev.T @ Rwc) - 1) / 2
            self.rate = math.degrees(math.acos(max(-1.0, min(1.0, c)))) / (t - self.t_prev)
            if self.rate >= self.sacc_dps: self.sacc_until = t + self.sacc_hold
        self.R_prev = Rwc; self.t_prev = t

    def saccade(self, t):
        return self.sacc and t is not None and t <= self.sacc_until

    # ---- net frames, before the tracker update: the gate mask (None = no gate)
    def gate(self, t, mask, ep, Rwc):
        self.last = {}
        if not self.on: return None
        m = (mask > 0).astype(np.uint8)
        nl, lab, stats, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        blobs = []
        if nl > 1:
            rays = self.pix_dir(Rwc, cen[1:, 0].astype(float), cen[1:, 1].astype(float))
            sc = None
            if self.nm:
                s = np.expm1(ep[..., 0] * 4.0); c = np.expm1(ep[..., 1] * 4.0)
                sc = cv2.resize((s * np.minimum(c, 1.0)).astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
            for l in range(1, nl):
                e = float(sc[lab == l].mean()) if sc is not None else 0.0
                blobs.append({'ray': unit(rays[l - 1]), 'rad': math.sqrt(stats[l, cv2.CC_STAT_AREA] / math.pi) / self.fpx, 'epi': e, 'l': l})
        self.nf += 1
        allow = np.ones(len(blobs), bool); why = {}
        # NM chain (always updated when NM=1, so the history is there after a saccade)
        if self.nm:
            for b in blobs:
                par = None
                for back, fr in enumerate(reversed(self.frames), start=1):
                    if back > self.nm_m - 1: break
                    best = None
                    for o in fr:
                        a = math.acos(max(-1.0, min(1.0, float(b['ray'] @ o['ray']))))
                        if a <= math.radians(self.nm_deg) * back + b['rad'] + o['rad'] and (best is None or a < best[0]): best = (a, o)
                    if best is not None: par = best[1]; break
                hits = [h for h in (par['hits'] if par else []) if h > self.nf - self.nm_m] + [self.nf]
                ek = [h for h in (par['ek'] if par else []) if h > self.nf - self.nm_m] + ([self.nf] if b['epi'] >= self.nm_epi else [])
                b['hits'], b['ek'] = hits, ek
            self.frames.append(blobs)
            while len(self.frames) > self.nm_m: self.frames.popleft()
            for k, b in enumerate(blobs):
                if len(b['hits']) < self.nm_n or len(b['ek']) < self.nm_ek: allow[k] = False; why['nm'] = why.get('nm', 0) + 1
        if self.stillw and self.bans:
            self.bans = [x for x in self.bans if t - x[0] <= self.ban_s]
            for k, b in enumerate(blobs):
                if any(math.degrees(math.acos(max(-1.0, min(1.0, float(b['ray'] @ r))))) <= self.ban_deg for _, r in self.bans):
                    if allow[k]: why['ban'] = why.get('ban', 0) + 1
                    allow[k] = False
        if self.saccade(t):
            why['sacc'] = int(allow.sum()); allow[:] = False
        gm = np.zeros(m.shape, np.uint8)
        ok = [b['l'] for k, b in enumerate(blobs) if allow[k]]
        if ok: gm[np.isin(lab, ok)] = 1
        self.last = {'n': len(blobs), 'ok': len(ok), 'why': why, 'rate': round(self.rate, 1)}
        return gm

    # ---- every frame, after the tracker update: world still test -> True = drop the lock now
    def still(self, t, lock_id, track, ray, floor, half, rob):
        if not self.stillw or t is None: return False
        if not track:
            self.hist.clear(); self.hist_id = None; return False
        if lock_id != self.hist_id:
            self.hist.clear(); self.hist_id = lock_id
        self.hist.append((t, unit(ray), None if floor is None else np.asarray(floor, float), max(half, 1), np.asarray(rob, float)))
        while self.hist and t - self.hist[0][0] > self.s_s: self.hist.popleft()
        H = list(self.hist); self.sdbg = None
        if len(H) < 8 or H[-1][0] - H[0][0] < 0.9 * self.s_s: return False
        hs = np.array([h[3] for h in H], float); k3 = max(len(hs) // 3, 1)
        a_, b_ = float(np.median(hs[:k3])), float(np.median(hs[-k3:]))   # size trend: first vs last third (medians; robust to blob jitter)
        self.sdbg = {'size': [round(a_, 1), round(b_, 1)]}
        if max(a_, b_) / max(min(a_, b_), 1) > self.s_size and abs(a_ - b_) > self.s_size_px: return False
        fl = [h[2] for h in H if h[2] is not None]
        still = False
        if len(fl) >= 0.6 * len(H):
            F = np.array(fl); med = np.median(F, 0); d = float(np.linalg.norm(med - np.array(H[-1][4])))
            fs = float(np.linalg.norm(F - med, axis=1).max())
            still = fs <= max(self.s_m, 0.08 * d)
            self.sdbg.update(floor=round(fs, 3), d=round(d, 2))
        Rr = np.array([h[1] for h in H]); mr = unit(Rr.mean(0))
        spread = math.degrees(math.acos(max(-1.0, min(1.0, float((Rr @ mr).min())))))
        P = np.array([h[4] for h in H]); moved = float(np.linalg.norm(P - P[0], axis=1).max())
        still = still or (spread <= self.s_deg and moved <= self.s_move)
        self.sdbg.update(spread=round(spread, 2), moved=round(moved, 3))
        if still:
            self.bans.append((t, unit(np.array([h[1] for h in H]).mean(0))))
            self.hist.clear()
        return still
