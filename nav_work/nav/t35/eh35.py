"""t35/eh35.py: design 055 T35 object-level hold of a stopped / slowing target (flags default off; off = c3m3 rows).

EH=e:TAU[:G] | p[:G]   (needs TRUST + SHOLD with VH; with EH on the SHOLD VH hold is replaced by this one)
  Template: on every frame of a REAL tracker lock that is trusted (earned motion evidence: TRUST strong epi frame; with MEARN also
  for memory relocks) the lock's full-res object mask + the frame's grey image are kept, plus the lock's image velocity after the
  camera step (EMA of mask-centre residual vs the camera-carried previous centre, clipped) and the appearance table (TR.last_tr).
  Start: the lock ends (tracker not tracking, or ends via a SHOLD VH start) and the last real frame was such a trusted lock, the drop
  is not 'net_still' (3 s still rule) / 'switched' / 'untrusted'. Any image speed (VH needed <= 3 px/frame).
  Every frame while holding: predicted centre = camera homography (Hm, floor plane) of the last centre + velocity (x EHVD=0.85 per
  frame, decays to 0).
  e (edge match): the template = 2-channel Sobel gradient (gx, gy) of the last good frame inside the object mask dilated by 2 px
    (outline + inner edges), at the pyramid level L in {1,2,4,8} keeping the mask box <= EHA (1600) px and R/L <= 8. Search the current
    gradient in a ROI around the prediction (radius R = EHR (20) + 0.15 |camera shift| + 0.5 |v| full-res px, >= 3 px at L),
    masked TM_CCOEFF_NORMED, scales {1/1.06, 1, 1.06}. Accept if peak >= TAU and the peak is not on the ROI border (border = it
    moved further than predicted). Accepted -> the template, mask and centre move to the match (template refreshed from this frame).
  p (position only): no matching, the mask is carried to the prediction.
  Both: on a net frame the carried / matched mask must not look against the target (appearance LLR >= TR.hs when a table exists).
  Still rule: e: a match whose residual vs the camera-only carried centre is <= EHST (3) px at scale 1 counts still, anything else
  (moved or grew / shrank) resets the count (threshold max(EHST, L): the match is quantised to L px); p: every frame counts still. The count starts at the tracker's still_frames at the
  lock end; the hold ends at 45 (3 s). Hard cap EHMAX (150) frames. Also ends: mask box > 50 % out of the picture, the tracker
  locks something (hand-back: the matched mask is written into TR.mem every frame (EHM=1), so SHOLD's memory relock picks up the
  net blob at the matched place when it comes back), match / LLR failure.
  Output while holding: st 'track', (u, v) = mask centre, half from the lock, trs + ['eh'].
EHV=0 (default): the SHOLD VH hold is switched off and replaced. EHV=1: additive - VH kept; frames where VH holds are left exactly as c3m3;
  EH starts only at lock ends where VH does not start (e.g. image speed > 3 px/frame). EHV=2: EHV=1 + when a VH hold ends EARLY (budget
  left > 0: LLR / mask out / ...), EH takes over at the VH mask place (anchor = the last real lock, still count = 45 - VH budget left).
  G > 0 (no-fresh-lock guard, T14 lesson): after a hold ends by a FAILED match / LLR (not time, not hand-back), for G frames net
  components whose centre is within 2 x max(box half, 40) px of the last held centre and that do not overlap the held mask
  (dilated 15 px) are removed from the tracker's net mask (no fresh / chain lock there; the memory relock stays possible).
"""
import math, os, json
import numpy as np, cv2
import app_g
from trust13 import app_score

STILL_RULE = 45


def _box(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _car(H, u, v):
    p = H @ np.array([u, v, 1.0]); return float(p[0] / p[2]), float(p[1] / p[2])


class EdgeHold:
    def __init__(self, K, TR, spec=None):
        spec = spec or os.environ.get('EH', '0'); a = spec.split(':'); env = os.environ.get
        self.mode = a[0]; assert self.mode in ('e', 'p'), spec
        self.tau = float(a[1]) if self.mode == 'e' else None
        gi = 2 if self.mode == 'e' else 1
        self.G = int(a[gi]) if len(a) > gi else 0
        self.vd = float(env('EHVD', '0.85')); self.R0 = float(env('EHR', '20')); self.A = float(env('EHA', '1600'))
        self.stpx = float(env('EHST', '3')); self.hmax = int(env('EHMAX', '150')); self.memw = env('EHM', '1') == '1'; self.smarg = float(env('EHSM', '0.03')); self.dmin = float(env('EHD', '0'))
        self.TR = TR; assert TR is not None and TR.mem_on, 'EH needs SHOLD'
        self.vhm = int(env('EHV', '0')); self.vhp = None
        if self.vhm == 0: TR.vh = False   # EHV=0: this hold replaces the SHOLD VH hold; 1: added where VH does not start; 2: + takes over a VH hold that ended early
        self.tpl = None; self.h = None; self.guard = None; self.prev_real = False; self.prev_c = None
        self.n = dict(start=0, frames=0, end_fail=0, end_llr=0, end_still=0, end_cap=0, end_out=0, end_hand=0, guard_frames=0, guard_px=0,
                      start_drop={}); self.log = None
        self.H, self.W = 360, 640

    def open_log(self, p): self.log = open(p, 'w')

    def close(self, p):
        if self.log: self.log.close()
        json.dump(self.n, open(p, 'w'))

    # ------------------------------------------------------------------ before the tracker: no-fresh-lock guard
    def gate(self, rn):
        g = self.guard
        if g is None or rn is None: return
        g['left'] -= 1
        if g['left'] < 0: self.guard = None; return
        m = rn['mask']; s = m.shape[1] / self.W
        n, lab, st, ce = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
        if n <= 1: return
        md = g['md']; md = md if md.shape == m.shape else cv2.resize(md, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
        cu, cv_, r = g['c'][0] * s, g['c'][1] * s, g['r'] * s
        kill = np.zeros(n, bool)
        for l in range(1, n):
            if math.hypot(ce[l][0] - cu, ce[l][1] - cv_) > r: continue
            x, y, w, h_ = st[l, :4]
            if (md[y:y + h_, x:x + w][lab[y:y + h_, x:x + w] == l] > 0).any(): continue
            kill[l] = True
        if kill.any():
            km = kill[lab]; self.n['guard_px'] += int(km.sum()); m = m.copy(); m[km] = 0; rn['mask'] = np.ascontiguousarray(m, np.uint8)
        self.n['guard_frames'] += 1

    # ------------------------------------------------------------------ after TR.post
    def post(self, st, u, v, half, trs, trk, no, rgb, Hm, fr, i):
        self.H, self.W = rgb.shape[:2]
        out = self._post(st, u, v, half, trs, trk, no, rgb, Hm, fr, i); self._dprev = dict(trk.drops); return out

    def _post(self, st, u, v, half, trs, trk, no, rgb, Hm, fr, i):
        TR = self.TR; H = np.asarray(Hm, float)
        vh_now = isinstance(trs, list) and 'hold' in trs
        real = st == 'track' and not vh_now
        gray = None
        if self.tpl is not None and not self.prev_real and self.h is None and self.vhp is None and not vh_now: self.tpl = None
        if real:
            if self.h is not None: self._end('hand', i)
            self.guard = None
            om = trk.object_mask
            ok = TR.trusted and om is not None and om.any()
            if ok:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); m = (om > 0).astype(np.uint8); b = _box(m)
                c = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                vel = (0.0, 0.0); org = c; md = 0.0
                if self.tpl is not None:   # travel of the lock after the camera step since its first trusted frame
                    org = _car(H, *self.tpl['org']); md = max(self.tpl['md'], math.hypot(c[0] - org[0], c[1] - org[1]))
                if self.tpl is not None and self.prev_c is not None:
                    pu, pv = _car(H, *self.prev_c); r = (c[0] - pu, c[1] - pv); ov = self.tpl['v']
                    vel = (0.5 * ov[0] + 0.5 * r[0], 0.5 * ov[1] + 0.5 * r[1]); sp = math.hypot(*vel)
                    if sp > 40: vel = (vel[0] * 40 / sp, vel[1] * 40 / sp)
                self.tpl = dict(g=gray, m=m, b=b, c=c, v=vel, half=int(half), still=int(trk.still_frames), org=org, md=md,
                                L=TR.last_tr[1] if TR.last_tr is not None else None)
                self.prev_c = c
            else:
                self.tpl = None; self.prev_c = None
            self.prev_real = ok
            return st, u, v, half, trs
        # not a real lock this frame
        if vh_now and self.vhm > 0:   # the SHOLD VH hold has it: leave the frame as c3m3; remember its budget / place
            self.prev_real = False
            self.vhp = dict(left=TR.hold['left'] if TR.hold is not None else 0, mb=_box(TR.mem['mask']) if TR.mem is not None else None)
            return st, u, v, half, trs
        vhp, self.vhp = self.vhp, None
        if self.h is None and self.vhm == 2 and vhp is not None and vhp['left'] > 0 and vhp['mb'] is not None and self.tpl is not None and self.tpl['md'] >= self.dmin:
            # the VH hold ended early (LLR / mask left / ...): take over from its place, anchored on the last real lock
            t = self.tpl; b = t['b']; Hh, Ww = t['m'].shape; pad = 8; mb = vhp['mb']
            awin = (max(0, b[0] - pad), max(0, b[1] - pad), min(Ww, b[2] + pad), min(Hh, b[3] + pad))
            aw = ((awin[0] + awin[2]) / 2.0, (awin[1] + awin[3]) / 2.0)
            sx, sy = (mb[0] + mb[2] - b[0] - b[2]) / 2.0, (mb[1] + mb[3] - b[1] - b[3]) / 2.0
            self.h = dict(ag=t['g'], am=t['m'], awin=awin, aw=aw, cache={}, m=t['m'], b=(b[0] + sx, b[1] + sy, b[2] + sx, b[3] + sy), c=(aw[0] + sx, aw[1] + sy), s=1.0,
                          v=(0.0, 0.0), half=t['half'], still=STILL_RULE - vhp['left'], L=t['L'], k=0, i0=i)
            self.n['start'] += 1; self.n['start_drop']['vh_end'] = self.n['start_drop'].get('vh_end', 0) + 1
            if self.log: self.log.write(json.dumps({'ev': 'start', 'i': i, 'drop': ['vh_end'], 'md': round(t['md'], 1), 'c': self.h['c'], 'still': self.h['still']}) + '\n')
        if self.h is None and self.prev_real and self.tpl is not None:
            dr = trk.drops; dd = [k for k in dr if dr[k] != self._dprev.get(k, 0)] if hasattr(self, '_dprev') else []
            if not any(d in ('net_still', 'switched', 'untrusted') for d in dd) and self.tpl['md'] >= self.dmin:
                t = self.tpl
                b = t['b']; Hh, Ww = t['m'].shape; pad = 8
                awin = (max(0, b[0] - pad), max(0, b[1] - pad), min(Ww, b[2] + pad), min(Hh, b[3] + pad))
                aw = ((awin[0] + awin[2]) / 2.0, (awin[1] + awin[3]) / 2.0)
                vel = t['v']
                self.h = dict(ag=t['g'], am=t['m'], awin=awin, aw=aw, cache={}, m=t['m'], b=b, c=aw, s=1.0, v=vel, half=t['half'], still=t['still'],
                              L=t['L'], k=0, i0=i)
                self.n['start'] += 1
                for d in dd or ['none']: self.n['start_drop'][d] = self.n['start_drop'].get(d, 0) + 1
                if self.log: self.log.write(json.dumps({'ev': 'start', 'i': i, 'drop': dd, 'md': round(t['md'], 1), 'c': t['c'], 'v': t['v'], 'still': t['still']}) + '\n')
        self.prev_real = False
        if self.h is None:
            return st, u, v, half, trs
        res = self._step(H, rgb, no, i, gray)
        if res is None:
            if isinstance(trs, list) and 'hold' in trs:   # (VH is off with EH; kept for safety)
                st, u, v, half = 'acquire', None, None, 0
            return st, u, v, half, trs
        self.n['frames'] += 1
        trs = (trs if isinstance(trs, list) else ([] if trs is None else list(trs))) + ['eh']
        return 'track', res[0], res[1], self.h['half'], trs

    def _end(self, why, i):
        h = self.h
        if why in ('fail', 'llr') and self.G > 0 and h is not None:
            b = h['b']; r = 2 * max(h['half'], 40, (b[2] - b[0]) / 2, (b[3] - b[1]) / 2)
            self.guard = dict(left=self.G, c=h['c'], r=r, md=cv2.dilate(h['m'], np.ones((31, 31), np.uint8)))
        self.n['end_' + why] += 1
        if self.log: self.log.write(json.dumps({'ev': 'end', 'why': why, 'i': i, 'k': h['k'] if h else -1}) + '\n')
        self.h = None; self.tpl = None

    def _step(self, H, rgb, no, i, gray):
        """one hold frame. State: anchor = the last real trusted lock frame (grey window, mask, window centre aw); now: window centre c
        and scale s (anchor -> now: p -> c + s (p - aw)). The anchor template is matched every frame (no template refresh = no drift)."""
        h = self.h; TR = self.TR
        c0 = h['c']; cc = _car(H, *c0)   # camera-only carried centre
        cam = math.hypot(cc[0] - c0[0], cc[1] - c0[1])
        vx, vy = h['v']; pc = (cc[0] + vx, cc[1] + vy)
        h['k'] += 1
        if h['k'] > self.hmax: self._end('cap', i); return None
        b = h['b']; w, hh = b[2] - b[0], b[3] - b[1]
        dx, dy = pc[0] - c0[0], pc[1] - c0[1]
        nb = (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)
        ix = max(0.0, min(nb[2], self.W) - max(nb[0], 0)) * max(0.0, min(nb[3], self.H) - max(nb[1], 0))
        if ix < 0.5 * w * hh: self._end('out', i); return None
        score = None
        if self.mode == 'p':
            newc = pc; scale = h['s']; still = True
        else:
            if gray is None: gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            R = self.R0 + 0.15 * cam + 0.5 * math.hypot(vx, vy)
            m = self._match(h, gray, pc, R)
            if m is None: self._end('fail', i); return None
            newc, scale, score, Lm = m
            still = scale == h['s'] and math.hypot(newc[0] - cc[0], newc[1] - cc[1]) <= max(self.stpx, Lm)
        aw = h['aw']
        M = np.float32([[scale, 0, newc[0] - scale * aw[0]], [0, scale, newc[1] - scale * aw[1]]])
        nm = cv2.warpAffine(h['am'], M, (self.W, self.H), flags=cv2.INTER_NEAREST, borderValue=0)
        nbx = _box(nm)
        if nbx is None: self._end('out', i); return None
        # appearance: the moved mask must not look against the target (net frames only, like the VH hold)
        if no is not None and h['L'] is not None:
            sm = nm[::2, ::2] > 0
            if int(sm.sum()) >= app_g.MINPX and app_score(h['L'], rgb, sm) < TR.hs:
                self._end('llr', i); return None
        h['still'] = h['still'] + 1 if still else 0
        if h['still'] >= STILL_RULE: self._end('still', i); return None
        if self.mode == 'e':
            # image velocity of the target after the camera step, decaying toward 0 (it is taken to be stopping)
            r = (newc[0] - cc[0], newc[1] - cc[1]); h['v'] = (self.vd * (0.5 * vx + 0.5 * r[0]), self.vd * (0.5 * vy + 0.5 * r[1]))
        else:
            h['v'] = (vx * self.vd, vy * self.vd)
        h['m'] = nm; h['b'] = nbx; h['c'] = newc; h['s'] = scale
        if self.memw:
            if TR.mem is not None: TR.mem['mask'] = nm.copy()
            else: TR.mem = dict(mask=nm.copy(), L=h['L'], left=TR.life)
        if self.log: self.log.write(json.dumps({'ev': 'h', 'i': i, 'c': [round(newc[0], 1), round(newc[1], 1)], 'sc': None if score is None else round(score, 3),
                                                's': round(scale, 4), 'still': h['still']}) + '\n')
        ys, xs = np.nonzero(nm)
        return float(xs.mean()), float(ys.mean())

    def _tpl(self, h, L, s):
        k = (L, round(s, 5)); C = h['cache']
        if k not in C:
            x0, y0, x1, y1 = h['awin']
            sz = (max(4, int(round((x1 - x0) * s / L))), max(4, int(round((y1 - y0) * s / L))))
            tg = cv2.resize(h['ag'][y0:y1, x0:x1], sz, interpolation=cv2.INTER_AREA).astype(np.float32)
            tm = cv2.dilate(cv2.resize(h['am'][y0:y1, x0:x1], sz, interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8))   # outline +2 px at L
            T = np.dstack([cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3)])
            ok = float(np.abs(T[tm > 0]).mean()) >= 2.0 if (tm > 0).any() else False
            C[k] = (T, np.dstack([tm, tm]).astype(np.float32), sz, ok)
        return C[k]

    def _match(self, h, gray, pc, R):
        """anchor template at scales s x {1, 1/1.06, 1.06} around the predicted window centre pc -> (centre, scale, score, L) or None"""
        x0, y0, x1, y1 = h['awin']; s0 = h['s']; w, hh = (x1 - x0) * s0, (y1 - y0) * s0
        L = 1
        while ((w / L) * (hh / L) > self.A or R / L > 8) and L < 8: L *= 2
        Rl = max(3, int(math.ceil(R / L)))
        best = None
        for s in (s0, s0 / 1.06, s0 * 1.06):
            if not (0.4 <= s <= 2.5): continue
            T, Ms, ts, ok = self._tpl(h, L, s)
            if not ok: return None   # no edges to match
            sx0, sy0 = int(math.floor(pc[0] - ts[0] * L / 2.0 - Rl * L)), int(math.floor(pc[1] - ts[1] * L / 2.0 - Rl * L))
            sx1, sy1 = sx0 + (ts[0] + 2 * Rl) * L, sy0 + (ts[1] + 2 * Rl) * L
            cx0, cy0, cx1, cy1 = max(0, sx0), max(0, sy0), min(self.W, sx1), min(self.H, sy1)
            if cx1 - cx0 < L * ts[0] or cy1 - cy0 < L * ts[1]: continue
            sg = cv2.resize(gray[cy0:cy1, cx0:cx1], ((cx1 - cx0) // L, (cy1 - cy0) // L), interpolation=cv2.INTER_AREA).astype(np.float32)
            S = np.dstack([cv2.Sobel(sg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sg, cv2.CV_32F, 0, 1, ksize=3)])
            if S.shape[0] < ts[1] or S.shape[1] < ts[0]: continue
            r = np.nan_to_num(cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED, mask=Ms), nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, mv, _, ml = cv2.minMaxLoc(r)
            gx, gy = ml[0] + (cx0 - sx0) // L, ml[1] + (cy0 - sy0) // L
            # border peak of the full search window = moved further than predicted (sides cut by the picture edge are allowed)
            border = (gx == 0 and cx0 == sx0) or (gy == 0 and cy0 == sy0) or (gx >= 2 * Rl and cx1 == sx1) or (gy >= 2 * Rl and cy1 == sy1)
            if s != s0: mv -= self.smarg   # keep the scale unless another one is clearly better
            if best is None or mv > best[0]:
                best = (mv, s, (cx0 + ml[0] * L + ts[0] * L / 2.0, cy0 + ml[1] * L + ts[1] * L / 2.0), border)
        if best is None or best[0] < self.tau or best[3]: return None
        return best[2], best[1], best[0], L
