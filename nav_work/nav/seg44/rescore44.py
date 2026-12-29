"""seg44/rescore44.py ARM [ARM..]: rescore online twin arms with the seg44 mask truth, side by side with the old v19 box truth.
Seeds = the 24 T42 seeds (t42b/q42b.sh). Inputs: t34/truth/frames_TAG_live_v19.npz (trk, on, vis, u, v), t34/truth/TAG.truth19.npz
(speed, sim_t, projected box x0..y1), seg44/seg/TAG.seg44.npz.
Mask truth (same definitions as score_h21 TRUTH=v19, only the truth pixels change):
  vis = mask >= 40 px and pose known (pok); frames without a pose (before the first truth read) are cannot-tell (excluded from vis)
  on  = tracking and a mask px within 25 px (square window) of the track point; mask < 1 px: track point inside the projected box bbox + 10 px
Label rule L (user, 2026-12-18): a still target (speed <= 0.1) counts only while still < 3 s AND it was seen moving (vis & moving)
  >= 0.5 s within the 3 s before the stop; otherwise it is not a target: not visible-target, a lock on it is wrong.
Metrics per seed: kept3 (vis & still < 3 s, still time from sim_t as finl40), fk (t36 fair keep), AW/trk, vw, trk%; arm value = mean over seeds
(finl40 style), pooled in brackets. Old = v19 box (existing on/vis); oldL = old + rule L; mask; maskL = mask + rule L.
Huge frames: old projected box w > 360 or h > 640; counted inside the old kept3 frames: their mask visibility and on/off.
Writes res/rescore44_ARM.json and prints the table."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t36')
import fair36
from render44 import mask_of
SEEDS = [214, 216, 217, 218, 219, 220, 222, 224, 226, 227, 228, 229, 230, 232, 233, 234, 236, 237, 238, 239, 240, 241, 242, 246]
NEAR, PAD = 25, 10


def still_time(sp, tt):
    n = len(sp); ss = np.zeros(n); t0 = None
    for i in range(n):
        if sp[i] <= 0.1: t0 = tt[i] if t0 is None else t0; ss[i] = tt[i] - t0
        else: t0 = None
    return ss


def rule_L(vis, sp, tt, ss):
    """target mask: moving, or still < 3 s and seen moving >= 0.5 s in the 3 s before the stop"""
    mov = sp > 0.1; n = len(sp); ok = mov.copy()
    vm = vis & mov
    i = 0
    while i < n:
        if mov[i]: i += 1; continue
        j = i
        while j < n and not mov[j]: j += 1
        ts = tt[i]; w = (tt >= ts - 3.0) & (tt < ts) & vm
        dt = np.median(np.diff(tt)) if n > 1 else 1 / 15
        seen = w.sum() * min(dt, 0.1)
        if seen >= 0.5: ok[i:j] = ss[i:j] < 3.0
        i = j
    return ok


def metrics(trk, on, vis, sp, tt, ss, unk=None):
    k3 = vis & (ss < 3.0)
    if unk is not None: k3 &= ~unk
    _, fk, _, _ = fair36.masks(vis, sp, unk=unk)
    return dict(kept3=100 * on[k3].mean() if k3.any() else np.nan, n3=int(k3.sum()), on3=int(on[k3].sum()),
                fk=100 * on[fk].mean() if fk.any() else np.nan, nfk=int(fk.sum()), onfk=int(on[fk].sum()),
                awt=100 * (trk & ~on).sum() / max(trk.sum(), 1), aw=int((trk & ~on).sum()), trk=int(trk.sum()),
                vw=100 * (trk & vis & ~on).sum() / max((trk & vis).sum(), 1), vwn=int((trk & vis & ~on).sum()), tv=int((trk & vis).sum()),
                nvis=int(vis.sum()))


def one(tag):
    Q = np.load(f'{N}/t34/truth/frames_{tag}_live_v19.npz'); Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz')
    S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
    n = len(Q['vis']); trk = Q['trk'][:n].astype(bool); on0 = Q['on'][:n].astype(bool); vis0 = Q['vis'][:n].astype(bool)
    u, v = Q['u'][:n], Q['v'][:n]; sp = Z['speed'][:n]; tt = Z['sim_t'][:n]; ss = still_time(sp, tt)
    assert np.allclose(S['sim_t'][:n], tt)
    npx = S['npx'][:n]; pok = S['pok'][:n].astype(bool); pb = S['pb'][:n]
    visM = (npx >= 40) & pok
    near = np.zeros(n, bool)
    for i in np.nonzero(trk & (npx > 0))[0]:
        if not np.isfinite(u[i]): continue
        x0, y0, x1, y1 = S['mb'][i]
        if u[i] < x0 - NEAR or u[i] > x1 + NEAR or v[i] < y0 - NEAR or v[i] > y1 + NEAR: continue
        m = mask_of(S, i)
        a0, a1 = int(max(0, u[i] - NEAR)), int(min(360, u[i] + NEAR + 1)); b0, b1 = int(max(0, v[i] - NEAR)), int(min(640, v[i] + NEAR + 1))
        near[i] = m[b0:b1, a0:a1].any()
    inpb = np.isfinite(pb[:, 0]) & (u >= pb[:, 0] - PAD) & (u <= pb[:, 2] + PAD) & (v >= pb[:, 1] - PAD) & (v <= pb[:, 3] + PAD)
    onM = trk & np.where(npx > 0, near, inpb)
    unk = ~pok
    L0 = rule_L(vis0, sp, tt, ss); LM = rule_L(visM, sp, tt, ss)
    R = dict(old=metrics(trk, on0, vis0, sp, tt, ss), oldL=metrics(trk, on0 & L0, vis0 & L0, sp, tt, ss),
             mask=metrics(trk, onM, visM, sp, tt, ss, unk), maskL=metrics(trk, onM & LM, visM & LM, sp, tt, ss, unk))
    huge = ((Z['x1'] - Z['x0'])[:n] > 360) | ((Z['y1'] - Z['y0'])[:n] > 640)
    k3o = vis0 & (ss < 3.0)
    h = huge & k3o
    R['huge'] = dict(k3_old=int(k3o.sum()), huge_k3=int(h.sum()), huge_vis_mask=int((h & visM).sum()), huge_hidden_mask=int((h & ~visM & pok).sum()),
                     huge_nopose=int((h & ~pok).sum()), on_old=int((h & on0).sum()), on_mask=int((h & onM).sum()),
                     on_to_off=int((h & on0 & ~onM).sum()), off_to_on=int((h & ~on0 & onM).sum()),
                     on_mask_L=int((h & onM & LM & visM).sum()), notarget_L=int((h & visM & ~LM).sum()))
    # all frames: agreement of vis / on between old and mask
    R['flip'] = dict(n=n, nopose=int((~pok).sum()), vis_old_only=int((vis0 & ~visM).sum()), vis_mask_only=int((visM & ~vis0).sum()),
                     on_old_only=int((on0 & ~onM).sum()), on_mask_only=int((onM & ~on0).sum()),
                     trk_nopose=int((trk & ~pok).sum()))
    return R


def main(arm):
    out = {}
    for s in SEEDS:
        tag = f'{arm}_l_s{s}'
        if not (os.path.exists(f'{N}/seg44/seg/{tag}.seg44.npz') and os.path.exists(f'{N}/t34/truth/frames_{tag}_live_v19.npz')): continue
        out[tag] = one(tag)
    json.dump(out, open(f'{N}/seg44/res/rescore44_{arm}.json', 'w'), indent=1)
    print(f'\n## {arm}: {len(out)} seeds')
    print('| truth | kept3 | fk | AW/trk | vw | kept3 frames | vis frames |')
    print('|---|---|---|---|---|---|---|')
    for k in ('old', 'oldL', 'mask', 'maskL'):
        mm = lambda f: np.nanmean([r[k][f] for r in out.values()])
        sm = lambda f: sum(r[k][f] for r in out.values())
        print(f"| {k} | {mm('kept3'):.1f} ({100 * sm('on3') / max(sm('n3'), 1):.1f}) | {mm('fk'):.1f} ({100 * sm('onfk') / max(sm('nfk'), 1):.1f}) | "
              f"{mm('awt'):.1f} ({100 * sm('aw') / max(sm('trk'), 1):.1f}) | {mm('vw'):.1f} ({100 * sm('vwn') / max(sm('tv'), 1):.1f}) | {sm('n3')} | {sm('nvis')} |")
    H = {k: sum(r['huge'][k] for r in out.values()) for k in next(iter(out.values()))['huge']}
    Fl = {k: sum(r['flip'][k] for r in out.values()) for k in next(iter(out.values()))['flip']}
    print('huge (old kept3 frames with w>360 or h>640):', json.dumps(H))
    print('all-frame flips old->mask:', json.dumps(Fl))
    return out


if __name__ == '__main__':
    for a in sys.argv[1:]: main(a)
