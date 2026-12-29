"""t7t/table_b.py: design 055 T7t plain (t7r) vs textured (t7t) mover, seeds 8/9, aligned: from TAG.netcheck2.json,
TAG.score_aligned.json, TAG.diag_a.jsonl."""
import json, numpy as np
R = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs'
print('| run | net flags box (>2%) robotd / truth / still | recall p50 (truth) | box blob acquirable % | acquire % (n) | acquire median s | kept while visible % | wrong locks / min run | wrong / min tracking | wrong locks while box visible | bearing err p50/p95 deg |')
print('|' + '---|' * 11)
for tag in ('t7r_l_s8', 't7t_l_s8', 't7r_l_s9', 't7t_l_s9'):
    try:
        nc = json.load(open(f'{R}/{tag}.netcheck2.json')); sc = json.load(open(f'{R}/{tag}.score_aligned.json'))
    except FileNotFoundError:
        continue
    rows = [json.loads(l) for l in open(f'{R}/{tag}.diag_a.jsonl')]
    Z = np.load(f'{R}/{tag}.truth.npz')
    N = [r for r in rows if r['net'] and 'flag_box' in r and Z['speed'][r['i']] > 0.1]
    acq = 100 * np.mean([any(c['ok'] for c in r['cands_on']) for r in N])
    a = sc['acquire']; mins = sc['frames'] / sc['fps'] / 60; w = sc['wrong']
    wv = sum(1 for x in w['list'] if x['vis'])
    b = sc['bearing_deg']['aligned']
    print(f"| {tag} | {nc['robotd']['flagged_pct']:.0f} / {nc['truth']['flagged_pct']:.0f} / {nc['still_truth']['flagged_pct']:.0f} | {nc['truth']['recall_p50']:.3f} | {acq:.1f} | "
          f"{100 * a['acquired'] / max(1, a['episodes']):.0f} ({a['acquired']}/{a['episodes']}) | {a['median_s']:.2f} | {sc['kept_vis_pct']:.1f} | {w['events'] / mins:.1f} | {w['per_min_tracking']:.1f} | {wv} | {b['p50']:.1f}/{b['p95']:.1f} |")
