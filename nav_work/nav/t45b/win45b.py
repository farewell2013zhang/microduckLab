"""t45b/win45b.py: the T45b look test (grow45b library) on a generic frame list -> verdicts per window (used by sim45b.py and
births45b_run.py; the twin case runner grow45b.py main has the same logic with extra diagnostics).
new_test(frames, K, PP, PS, zone0, W) with frames = [dict(k, t, rgb full RGB, R, C, fl (normal cam, height) or None, cells (ToF) or None)],
all frames inside one look window starting at frames[0]; zone0 = half-res bool candidate mask at frames[0] (lock mask) -> followed.
Returns dict(look, tile, comb, ms) for the window W (s)."""
import sys, time, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45b')
import grow45b as B
G = B.G


def new_test(frames, K, PP, PS, zone0, W):
    if not frames or zone0 is None or not zone0.any(): return dict(look='none', tile='none', comb='none', ms=None)
    t0 = frames[0]['t']; fr = [f for f in frames if f['t'] - t0 <= W + 1e-6]
    ws = fr[0]['k']; L2 = B.Look2(K, PS); TR = B.Tracks(PP); zone = zone0.copy(); pairs = []; infos = []; tile = False; tms = []
    for n, f in enumerate(fr):
        L2.push(f['k'], f['t'], f['rgb'], f['R'], f['C'], ws, None)
        a = time.perf_counter()
        if n > 0:
            z2 = L2.follow(zone); zone = z2 if z2.any() else zone
        if len(L2.lags) >= 2:
            lo, hi, _ = B.tile_rho(K, PP, f['R'], f['C'], fl=f.get('fl'), cells=f.get('cells'))
            if L2.ego(lo, hi):
                mv = L2.tiles2(); ver = TR.update(L2, mv, f['k'], f['t'])
                zt = B.zone_tiles(zone)
                if any((q['mask'] & zt).any() for q in ver): tile = True
                zm = G.foot_zmin(K, zone, f['R'], f['C'], f.get('fl')) if PP['FOOT'] else None
                if PP['OWNM'] == 1:
                    own, inf, iv = B.region_rel(L2, zone, K, lo, hi, zm); zlo, zhi, zah = iv if iv else (0, 0, 0)
                else:
                    own, inf = L2.region_abs(zone)
                    zlo, zhi = (float(lo[zt].min()), float(hi[zt].max())) if zt.any() else (PP['RFAR'], 1 / PP['ZNEAR']); zah = zhi
                for (L, D, sg, p3, sT) in own: pairs.append((f['t'], fr[n - L]['t'] if n - L >= 0 else f['t'] - 0.07 * L, D, sg, p3, sT, zlo, zhi, zah))
                if inf.get('spread') is not None: infos.append((inf['spread'], inf['border']))
        tms.append((time.perf_counter() - a) * 1000 + L2.ms.get('flow_h', 0))
    info = dict(spread=float(np.median([x[0] for x in infos])) if infos else 0.0, border=int(np.median([x[1] for x in infos]) >= 1) if infos else 1)
    zlo = min([p[6] for p in pairs], default=PP['RFAR']); zhi = max([p[7] for p in pairs], default=1 / PP['ZNEAR'])
    zah = max([p[8] for p in pairs], default=1 / PP['ZNEAR'])
    v, _ = B.ego_decide([p[:6] for p in pairs], zlo, zhi, PP, info, ahi=zah)
    tv = 'ok' if tile else 'unk'
    comb = 'ok' if (v == 'ok' or tile) else v
    return dict(look=v, tile=tv, comb=comb, ms=float(np.median(tms)) if tms else None)
