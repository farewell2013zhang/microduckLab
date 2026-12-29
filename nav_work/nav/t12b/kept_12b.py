"""t12b/kept_12b.py RUNDIR FZDIR ARM_A ARM_B SEEDS: design 055 T12b step 2 - why kept-visible differs between two arms.
Per run: visible frames V, kept = on/V, tracked share of visible, wrong share of tracked-visible, idle-visible split into
'after loss' (an on-target lock ended <= 3 s earlier) / 'other'; on-target lock losses while visible per 100 V and how many had
an APP gate deletion in the 6 rows before; kept by distance bin (score json). Detailed table -> stdout (redirect to a file)."""
import sys, json, numpy as np
RD, FZ, A, B = sys.argv[1:5]; SEEDS = [int(x) for x in sys.argv[5].split(',')]
def one(tag):
    Z = np.load(f'{FZ}/frames_{tag}_live_v.npz'); trk, vis, on = Z['trk'], Z['vis'], Z['on']
    K = [json.loads(l) for l in open(f'{RD}/{tag}.trk_live.jsonl')][:len(trk)]
    S = json.load(open(f'{RD}/{tag}.score_live_v_h.json'))
    n = len(trk); V = vis.sum(); TV = (trk & vis).sum(); O = (on & vis).sum()
    # on-target lock episodes: runs of trk with same lock path / id; loss = trk -> not trk while vis, after on in last 10 frames
    last_on = -10**9; lost_at = []; idle_after = 0; idle_other = 0; dels = 0
    for i in range(n):
        if on[i]: last_on = i
        if i > 0 and trk[i - 1] and not trk[i] and vis[i] and i - last_on <= 10:
            lost_at.append(i)
            if any((K[j].get('app') or [0, 0])[1] > 0 for j in range(max(0, i - 6), i)): dels += 1
        if vis[i] and not trk[i]:
            if i - last_on <= 90: idle_after += 1
            else: idle_other += 1
    # deletion base rate on tracking net rows
    rows = [k for k in K if k.get('app') is not None]; base = np.mean([k['app'][1] > 0 for k in rows]) if rows else 0
    kb = S.get('kept_vis_by_dist', {})
    return dict(tag=tag, V=int(V), kept=100 * O / max(V, 1), trkshare=100 * TV / max(V, 1), wrong=100 * (TV - O) / max(TV, 1),
                idle_after=int(idle_after), idle_other=int(idle_other), losses=len(lost_at), loss_rate=100 * len(lost_at) / max(V, 1),
                loss_del=dels, del_base=100 * base, by_dist=kb)
R = {}
for arm in (A, B):
    for s in SEEDS: R[(arm, s)] = one(f'{arm}_l_s{s}')
print('| run | V | kept | tracked/V | wrong/TV | idle after loss | idle other | losses (per100V) | losses w/ del<=6 rows | del rate % | kept by dist [s, %] 0-1/1-2/2-4/4+ |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for (arm, s), r in R.items():
    bd = ' '.join(f"{v[0]:.0f}s/{'-' if v[1] is None else f'{v[1]:.0f}'}" for v in r['by_dist'].values())
    print(f"| {r['tag']} | {r['V']} | {r['kept']:.1f} | {r['trkshare']:.1f} | {r['wrong']:.1f} | {r['idle_after']} | {r['idle_other']} | {r['losses']} ({r['loss_rate']:.2f}) | {r['loss_del']} | {r['del_base']:.1f} | {bd} |")
for arm in (A, B):
    X = [R[(arm, s)] for s in SEEDS]; V = sum(x['V'] for x in X)
    O = sum(x['kept'] * x['V'] / 100 for x in X); T = sum(x['trkshare'] * x['V'] / 100 for x in X)
    bins = {}
    for x in X:
        for k, v in x['by_dist'].items():
            b = bins.setdefault(k, [0, 0]); b[0] += v[0]; b[1] += v[0] * (v[1] or 0) / 100
    print(f"POOLED {arm}: V {V} kept {100*O/V:.1f} tracked/V {100*T/V:.1f} wrong/TV {100*(T-O)/T:.1f} idle_after {sum(x['idle_after'] for x in X)} idle_other {sum(x['idle_other'] for x in X)} losses {sum(x['losses'] for x in X)} w/del {sum(x['loss_del'] for x in X)} | by dist " + ' '.join(f"{k}: {b[0]:.0f}s kept {100*b[1]/max(b[0],1e-9):.0f}%" for k, b in bins.items()))
    print(f"  per-seed mean kept {np.mean([x['kept'] for x in X]):.1f}")
