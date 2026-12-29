"""t13e/cmp_rp13e.py: = t13b/cmp_rp.py columns for the T13e replay (h2 = F1 + A2 + c3) Be7f vs Et13e3 on t9b 37/39/42,
per recording and pooled; plus a check that the Be7f rerun reproduces t13a's rp_c3 frames (same config, read-only)."""
import json, numpy as np
O, R9, OA = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'
tags = ['t9b_l_s37', 't9b_l_s39', 't9b_l_s42']
print('T13e replay, h2 = F1 + A2 + c3 (TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5), ORACLE none, TRUTH=v')
print('% of visible frames: on / wrong / untracked moving / untracked still<=3s / untracked still>3s; vis-wrong = wrong share of tracked-visible time (score h); kept = h kept_vis_pct; to_wrong = new wrong locks')
print(f"{'net':8s} {'rec':10s} {'visible':>7s} {'on':>6s} {'wrong':>6s} {'unt_mv':>6s} {'st<=3':>6s} {'st>3':>6s} | {'vis-wrong':>9s} {'kept':>6s} {'to_wrong':>8s}")
for net in ('Be7f', 'Et13e3'):
    mode = 'rp_c3_' + net; C = np.zeros(6); VW = TV = TW = 0; KN = KD = 0
    for t in tags + ['pooled']:
        if t == 'pooled':
            c, vw, tv, tw = C, VW, TV, TW; kept = f'{KN / KD:.1f}' if KD else '-'
        else:
            Fz = np.load(f'{O}/frames_{t}_{mode}_v.npz'); Z = np.load(f'{R9}/{t}.truth.npz'); n = len(Fz['trk'])
            vis, trk, on = Fz['vis'], Fz['trk'], Fz['on']; mv = Z['speed'][:n] >= 0.05; st3 = Z['still_s'][:n] > 3
            c = np.array([vis.sum(), (vis & trk & on).sum(), (vis & trk & ~on).sum(), (vis & ~trk & mv).sum(), (vis & ~trk & ~mv & ~st3).sum(), (vis & ~trk & st3).sum()], float)
            h = json.load(open(f'{O}/out/{t}.score_{mode}_v_h.json'))['h']; vw, tv, tw = h['vis_wrong_s'], h['track_vis_s'], h['to_wrong']
            kept = f"{h['kept_vis_pct']:.1f}"; C += c; VW += vw; TV += tv; TW += tw
            # pooled kept: weight per-recording kept % by visible frames (kept_vis_pct is a per-recording share)
            KN += h['kept_vis_pct'] * c[0]; KD += c[0]
        print(f"{net:8s} {t:10s} {int(c[0]):7d} " + ' '.join(f'{100 * x / c[0]:6.1f}' for x in c[1:]) + f" | {100 * vw / max(tv, 1e-9):8.1f}% {kept:>6s} {tw:8d}")
print('pooled kept = visible-frame-weighted mean of per-recording kept_vis_pct (cmp_rp.py printed only per-recording kept)')
for t in tags:
    a, b = np.load(f'{OA}/frames_{t}_rp_c3_v.npz'), np.load(f'{O}/frames_{t}_rp_c3_Be7f_v.npz')
    d = sum(int((a[k] != b[k]).sum()) for k in ('trk', 'on', 'vis')) if len(a['trk']) == len(b['trk']) else 'len differs'
    print(f'check Be7f rerun vs t13a rp_c3 {t}: differing trk/on/vis entries = {d}')
