"""t80/mkbt.py R: table res/<R>_table.md from draw/<R>/*/metrics_*.json (boundary stage)."""
import sys, glob, json
R = sys.argv[1]; rows = ['| clip | old bpx/vis/stab/oncurve | new bpx/vis/stab | new on curve (visible / completion) | nreg old/new | new curve px inside a region | temporal curves/f | s/frame old/new |', '|---|---|---|---|---|---|---|---|']
for f in sorted(glob.glob(f'draw/{R}/*/metrics_*.json')):
    r = json.load(open(f)); o, n = r['old'], r['new']
    rows.append(f"| {r['clip']} | {o['bpx']:.0f} / {o['vis']:.2f} / {o['stab']:.2f} / {o['oncv']:.2f} | {n['bpx']:.0f} / {n['vis']:.2f} / {n['stab']:.2f} | {n['oncv']:.3f} ({n['onv']:.3f} / {n['onc']:.3f}) | {o['nreg']:.0f} / {n['nreg']:.0f} | {n.get('inner', float('nan')):.3f} | {n['ntemp']} | {r['sec_per_frame']['old']:.2f} / {r['sec_per_frame']['new']:.2f} |")
open(f'res/{R}_table.md', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
