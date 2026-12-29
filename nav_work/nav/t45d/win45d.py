"""t45d/win45d.py: the T45d saccade-and-hold look test (grow45d library) on a generic frame list (sim45d.py, births45d_run.py).
new_test(frames, K, PP, PS, zone0, W): frames = [dict(k, t, rgb, R (sensor), C, fl or None)], zone0 = half-res lock mask at frames[0]
(followed). Holds from the SENSOR rotation rate of the frames (emulated). W 0.5 -> hold budget HW5 within HH5 s; W 1.0 -> HW10 / HH10.
-> dict(look, tile, comb, ms, hold_t). comb = look 'ok' OR (verified track on the candidate AND look != 'rej' if VETO)."""
import sys, time, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45d')
import grow45d as D
C = D.C; B = D.B


def new_test(frames, K, PP, PS, zone0, W):
    if not frames or zone0 is None or not zone0.any(): return dict(look='none', tile='none', comb='none', ms=None, hold_t=0)
    HW, HH = (PP['HW5'], PP['HH5']) if W < 0.75 else (PP['HW10'], PP['HH10'])
    t0 = frames[0]['t']; fr = [f for f in frames if f['t'] - t0 <= HH + 1e-6]
    T = np.array([f['t'] for f in fr]); seg, _ = D.hold_flags(np.array([f['R'] for f in fr]), T, PP)   # seg = local index of the segment start
    sel, used, tl = D.win_select(seg, T, range(len(fr)), t0, HW, HH); usedset = set(used)
    L2 = D.Look4(K, PP); TR = C.Tracks3(PP); zone = zone0.copy(); HT = D.HoldTrack(zone, PP); tile = False; tms = []; prev = -2
    hold = {fr[j]['k'] for j in range(len(fr)) if seg[j] >= 0}
    for n, f in enumerate(fr):
        if n > max(used, default=-1): break
        sk = int(seg[n]); w0 = fr[sk]['k'] if sk >= 0 else f['k']
        L2.push(f['k'], f['t'], f['rgb'], f['R'], f['C'], w0, hold)
        a = time.perf_counter()
        HT.step(L2, sk, prev if n > 0 else -3, f['t'], PP, L2.buf[-1][6]); prev = sk
        if n in usedset and len(L2.lags) >= 2 and L2.ego(C.rho_init(K, PP, f['R'], f['C'], fl=f.get('fl'))):
            mv = L2.tiles3(); ver = TR.update(L2, mv, f['k'], f['t']); zt = B.zone_tiles(HT.zone)
            if any((q['mask'] & zt).any() for q in ver): tile = True
        tms.append((time.perf_counter() - a) * 1000 + L2.ms.get('flow_h', 0))
    v, st = HT.decide({s: T[s] if False else sel[s] for s in sel}, PP) if sel else ('none', [])
    comb = 'ok' if (v == 'ok' or (tile and not (PP.get('VETO', 0) and v == 'rej'))) else v
    return dict(look=v, tile='ok' if tile else ('unk' if used else 'none'), comb=comb, ms=float(np.median(tms)) if tms else None,
                hold_t=round(sum(sel[s] - max(T[s], t0) for s in sel), 3))
