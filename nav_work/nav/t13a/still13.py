"""t13a/still13.py SUF [SUF2...]: stopped-target analysis of T13a replays (12 tuning recordings).
Stop event = truth speed < 0.05 m/s for >= 8 frames after moving. For stops where the tracker was ON the target in the
frame before the stop: frames it stays on during the first 45 frames of the stop (hold), how the lock ended (drop reason),
and for the following restart (speed >= 0.05 again): visible frames until on the target again (re-acquire delay).
Also visible-frame budget: visible & still <= 3 s & not on (hold loss), visible & still > 3 s, visible & moving & not on."""
import sys, json, os, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'; R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
for suf in sys.argv[1:]:
    A = dict(stops=0, held45=0, hold_frames=0, hold_vis=0, ends={}, restarts=0, re_on=0, re_delay=[], vis=0, st_le3_miss=0, st_le3=0, st_gt3=0, st_gt3_on=0, mv=0, mv_miss=0)
    for tag in TAGS:
        fz = f'{O}/frames_{tag}_rp_{suf}_v.npz'
        if not os.path.exists(fz): continue
        Z = np.load(fz); trk, vis, on = Z['trk'], Z['vis'], Z['on']; n = len(trk)
        K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{suf}.jsonl')][:n]
        T = np.load(f'{R9}/{tag}.truth.npz'); spd = T['speed'][:n]
        still = spd < 0.05
        # still run length so far
        run = np.zeros(n, int)
        for i in range(1, n): run[i] = run[i - 1] + 1 if still[i] else 0
        A['vis'] += int(vis.sum()); A['st_le3'] += int((vis & still & (run <= 45)).sum()); A['st_le3_miss'] += int((vis & still & (run <= 45) & ~on).sum())
        A['st_gt3'] += int((vis & still & (run > 45)).sum()); A['st_gt3_on'] += int((vis & still & (run > 45) & on).sum())
        A['mv'] += int((vis & ~still).sum()); A['mv_miss'] += int((vis & ~still & ~on).sum())
        i = 1
        while i < n:
            if still[i] and not still[i - 1]:
                j = i
                while j < n and still[j]: j += 1
                if j - i >= 8 and on[i - 1]:
                    A['stops'] += 1
                    w = range(i, min(j, i + 45))
                    A['hold_frames'] += int(on[list(w)].sum()); A['hold_vis'] += int(vis[list(w)].sum())
                    if on[list(w)].all(): A['held45'] += 1
                    # end of the lock
                    lid = K[i - 1]['id']; e = None
                    for q in range(i, min(n, j + 1)):
                        if K[q]['st'] != 'track' or K[q]['id'] != lid:
                            e = (K[q].get('dr') or ['?'])[0] + ('<3s' if q - i < 45 else '>3s'); break
                    A['ends'][str(e)] = A['ends'].get(str(e), 0) + 1
                    if j < n:
                        A['restarts'] += 1
                        if on[j]: A['re_delay'].append(0); A['re_on'] += 1
                        else:
                            q = j; dv = 0
                            while q < n and not on[q] and q < j + 150:
                                dv += int(vis[q]); q += 1
                            if q < n and on[q]: A['re_on'] += 1
                            A['re_delay'].append(dv)
                i = j
            else:
                i += 1
    d = np.array(A['re_delay']) if A['re_delay'] else np.zeros(1)
    print(f"{suf}: stops-from-on {A['stops']}, held all 45 {A['held45']}, on {A['hold_frames']}/{A['hold_vis']} vis frames in first 3 s; ends {A['ends']}")
    print(f"   restart {A['restarts']}: on again within 150 f {A['re_on']}, visible frames until on: p50 {np.median(d):.0f} p75 {np.percentile(d,75):.0f} sum {d.sum()}")
    print(f"   visible {A['vis']}: still<=3s {A['st_le3']} (not on {A['st_le3_miss']}), still>3s {A['st_gt3']} (on {A['st_gt3_on']}), moving {A['mv']} (not on {A['mv_miss']})")
