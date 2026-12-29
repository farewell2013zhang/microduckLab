"""t13d/hs13d.py SUF...: hold frames per replay variant (t13d): total, on target, visible-wrong, target moving (truth >= 0.05 m/s),
target not visible; T13d events summed."""
import sys, json, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d'; R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
for suf in sys.argv[1:]:
    H = dict(n=0, on=0, vw=0, mov=0, invis=0, mov_on=0); EV = {}
    for t in TAGS:
        Z = np.load(f'{O}/frames_{t}_rp_{suf}_v.npz'); vis, on = Z['vis'], Z['on']; n = len(on)
        K = [json.loads(l) for l in open(f'{O}/out/{t}.trk_rp_{suf}.jsonl')][:n]; sp = np.load(f'{R9}/{t}.truth.npz')['speed'][:n]
        for i, k in enumerate(K):
            for e, c in (k.get('x') or {}).items(): EV[e] = EV.get(e, 0) + c
            if 'hold' in (k.get('tr') or []):
                H['n'] += 1; H['on'] += int(on[i]); H['vw'] += int(vis[i] and not on[i]); H['invis'] += int(not vis[i])
                if sp[i] >= 0.05: H['mov'] += 1; H['mov_on'] += int(on[i])
    print(suf, 'hold', H, f"moving share {H['mov']/max(H['n'],1):.2f}", 'events', EV)
