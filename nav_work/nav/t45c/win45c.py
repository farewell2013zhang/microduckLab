"""t45c/win45c.py: the T45c depth-free look test (grow45c library) on a generic frame list (sim45c.py, births45c_run.py).
new_test(frames, K, PP, PS, zone0, W): frames = [dict(k, t, rgb, R, C, fl (normal cam, height) or None)], zone0 = half-res lock mask at
frames[0] (followed). -> dict(look, tile, comb, ms, st) for window W (s)."""
import sys, time, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45c')
import grow45c as C
B = C.B


def new_test(frames, K, PP, PS, zone0, W):
    if not frames or zone0 is None or not zone0.any(): return dict(look='none', tile='none', comb='none', ms=None)
    t0 = frames[0]['t']; fr = [f for f in frames if f['t'] - t0 <= W + 1e-6]
    ws = fr[0]['k']; L2 = C.Look3(K, PS); TR = C.Tracks3(PP); zone = zone0.copy(); pairs = []; infos = []; tile = False; tms = []
    for n, f in enumerate(fr):
        L2.push(f['k'], f['t'], f['rgb'], f['R'], f['C'], ws, None)
        a = time.perf_counter()
        if n > 0:
            z2 = L2.follow(zone); zone = z2 if z2.any() else zone
        if len(L2.lags) >= 2 and L2.ego(C.rho_init(K, PP, f['R'], f['C'], fl=f.get('fl'))):
            mv = L2.tiles3(); ver = TR.update(L2, mv, f['k'], f['t'])
            zt = B.zone_tiles(zone)
            if any((q['mask'] & zt).any() for q in ver): tile = True
            own, inf = C.own_pairs(L2, zone)
            for (L, D, sg, p3, sT) in own: pairs.append((f['t'], fr[n - L]['t'] if n - L >= 0 else f['t'] - 0.07 * L, D, sg, p3, sT))
            if inf.get('spread') is not None: infos.append((inf['spread'], inf['border']))
        tms.append((time.perf_counter() - a) * 1000 + L2.ms.get('flow_h', 0))
    info = dict(spread=float(np.median([x[0] for x in infos])) if infos else 0.0, border=int(np.median([x[1] for x in infos]) >= 1) if infos else 1)
    v, st = C.epi_decide(pairs, PP, info)
    comb = 'ok' if (v == 'ok' or tile) else v
    return dict(look=v, tile='ok' if tile else 'unk', comb=comb, ms=float(np.median(tms)) if tms else None)
