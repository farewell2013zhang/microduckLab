"""t45c/noise45c.py: effect of the sensor translation noise on the depth-free fit (tuning seeds s217+s218, chosen setting, G5):
variants .n0 (AR noise 0, realstep19 Ce only), .fin (0.7 mm), .n2 (1.4 mm), .tru (true translation). Prints a table, writes res/noise45c.md."""
import sys, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t45c'); import sum45c as S
out = ['| pose | synT ok % | synT still % | still pts move % | still pts still % | wrong cannot-tell still % | still pts median fit residual px | median se(rho) | median allowance a px | recall D5 / false per window |', '|---|---|---|---|---|---|---|---|---|---|']
for sfx, nm in (('.tru', 'truth'), ('.n0', 'sensor, AR 0'), ('.fin', 'sensor, AR 0.7 mm (main)'), ('.n2', 'sensor, AR 1.4 mm')):
    S.SFX = sfx; R = [r for r in S.load() if r['tag'] in S.GROUPS['tuning']]
    if not R: continue
    pc = lambda cls, v: 100 * np.mean([r['comb']['G5'] == v for r in R if r['cls'] == cls])
    ss = [r['st']['G5'] for r in R if r['cls'] == 'synS' and r.get('st', {}).get('G5', {}).get('res') is not None]
    d = S.dstats(R, 'D5')
    out.append(f"| {nm} | {pc('synT', 'ok'):.0f} | {pc('synT', 'rej'):.0f} | {pc('synS', 'ok'):.0f} | {pc('synS', 'rej'):.0f} | {pc('fixFunk', 'rej'):.0f} | "
               f"{np.median([s['res'] for s in ss]):.2f} | {np.median([s['srho'] for s in ss]):.2f} | {np.median([s['a'] for s in ss]):.2f} | {d['rec']:.0f} % / {d['fpw']:.2f} |")
open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t45c/res/noise45c.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
