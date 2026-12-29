"""t33/rule33.py ARM NET: the fixed T33 adopt-candidate rule (HANDOFF step 2):
 twin kept3 diff CI lower > -0.5 AND twin AW/trk diff CI upper < 0 (fin31 --twin row, c3c -> ARM, rec bootstrap);
 every sim domain (E and S): kept3 CI lower > -2 AND AW/trk CI upper < +2 (t31/res/fin31_c3m3_ARM_{E,S}.json);
 photo-domain recall (t7t/sim_eval7t.py photo_old, photo_gen recall_mean) not lower than Be7f's by > 2 points.
Reads res/fin31_ARM_E.txt (fin31 stdout). -> res/rule33_ARM.txt"""
import sys, json, re
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; arm, net = sys.argv[1:3]
L = []; ok = True
tw = [l for l in open(f'{N}/t33/res/fin31_{arm}_E.txt') if l.startswith('| twin12')][0]
nums = re.findall(r'([+-]?\d+\.\d+) \[([+-]?\s*\d+\.\d+),\s*([+-]?\s*\d+\.\d+)\]', tw)
(k3, k3lo, k3hi), _, (aw, awlo, awhi) = [tuple(float(x.replace(' ', '')) for x in t) for t in nums[:3]]
c = k3lo > -0.5 and awhi < 0; ok &= c
L.append(f"twin12 kept3 {k3:+.2f} [{k3lo:+.2f},{k3hi:+.2f}] (need lo > -0.5), AW/trk {aw:+.2f} [{awlo:+.2f},{awhi:+.2f}] (need hi < 0) -> {'PASS' if c else 'FAIL'}")
for st in ('E', 'S'):
    J = json.load(open(f'{N}/t31/res/fin31_c3m3_{arm}_{st}.json'))
    for d, v in J.items():
        if d == 'ALL': continue
        c = v['kept3'][1] > -2 and v['aw'][2] < 2; ok &= c
        L.append(f"sim {st} {d:8s} kept3 {v['kept3'][0]:+.2f} [{v['kept3'][1]:+.2f},{v['kept3'][2]:+.2f}] AW/trk {v['aw'][0]:+.2f} [{v['aw'][1]:+.2f},{v['aw'][2]:+.2f}] -> {'PASS' if c else 'FAIL'}")
A, B = json.load(open(f'{N}/t7t/res_net/sim_Be7f.json')), json.load(open(f'{N}/t7t/res_net/sim_{net}.json'))
for s in ('photo_old', 'photo_gen'):
    d = 100 * (B[s]['recall_mean'] - A[s]['recall_mean']); c = d >= -2; ok &= c
    L.append(f"{s} recall Be7f {100 * A[s]['recall_mean']:.1f} -> {net} {100 * B[s]['recall_mean']:.1f} ({d:+.1f}; need >= -2) bgFP {A[s]['bg_fp_pct']:.3f} -> {B[s]['bg_fp_pct']:.3f} -> {'PASS' if c else 'FAIL'}")
for s in ('seq', 'held', 'real'):
    if s in A and s in B: L.append(f"(info) {s} recall {100 * A[s]['recall_mean']:.1f} -> {100 * B[s]['recall_mean']:.1f}, bgFP {A[s]['bg_fp_pct']:.3f} -> {B[s]['bg_fp_pct']:.3f}, AP {A[s]['ap']:.3f} -> {B[s]['ap']:.3f}")
L.append(f"ADOPT-CANDIDATE RULE ({arm} / {net}): {'PASS' if ok else 'FAIL'}")
print('\n'.join(L)); open(f'{N}/t33/res/rule33_{arm}.txt', 'w').write('\n'.join(L) + '\n')
