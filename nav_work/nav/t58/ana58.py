"""t58/ana58.py TAG [TAG ..]: outline-edge score of fixed vs stored truth on re-rendered frames (logs/seg58_TAG.jsonl) -> summary lines.
Ratio = s_new / s_old (> 1 = fixed outline sits on stronger image edges). Also the T frames and the tt57 misaligned frames."""
import sys, json, numpy as np
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
TF = {'t54b_l_s271': [532, 538, 1560, 1561, 2002, 8827], 't42v_l_s217': [3949]}
for tag in sys.argv[1:]:
    R = [json.loads(l) for l in open(f'{D}/t58/logs/seg58_{tag}.jsonl')]
    R = [r for r in R if r['s_old'] and r['s_new']]; ch = [r for r in R if r['iou'] < 0.999]
    rat = np.array([r['s_new'] / r['s_old'] for r in ch]); iou = np.array([r['iou'] for r in ch])
    # tt57 misaligned frames (best offset >= 1.3x stored)
    mis = set()
    try:
        for l in open(f'{D}/t58/logs/tt57_{tag}.jsonl'):
            r = json.loads(l); b = max([x for x in r['dm'] + r['dr'] if x == x] or [0])
            if r['stored'] and b >= 1.3 * r['stored']: mis.add(r['f'])
    except FileNotFoundError: pass
    byf = {r['f']: r for r in R}
    s = f"{tag}: re-rendered visible {len(R)}, mask changed {len(ch)}; IoU old/new p10/p50 {np.percentile(iou, [10, 50]).round(3).tolist() if len(ch) else '-'}; " \
        f"score ratio new/old p10/p50/p90 {np.percentile(rat, [10, 50, 90]).round(3).tolist() if len(ch) else '-'}, better (>1.02) {int((rat > 1.02).sum())}, worse (<0.98) {int((rat < 0.98).sum())}"
    print(s)
    m2 = [byf[f] for f in sorted(mis) if f in byf]
    if mis: print(f"  tt57 misaligned frames {len(mis)}: in re-rendered set {len(m2)}, ratio new/old median {np.median([r['s_new'] / r['s_old'] for r in m2]) if m2 else float('nan'):.3f}, improved >1.02: {sum(r['s_new'] / r['s_old'] > 1.02 for r in m2)}")
    for f in TF.get(tag, []):
        r = byf.get(f); print(f'  T frame {f}:', 'not re-rendered (no filled state in its gap)' if r is None else f"iou {r['iou']:.3f} score old {r['s_old']:.2f} new {r['s_new']:.2f} ratio {r['s_new'] / r['s_old']:.3f}")
