"""t31/draw31.py BASE ARM SETTING DOMAIN [MAXN]: sequences where ARM's kept3 is lower than BASE's by > 0.5 pt; per sequence draws the middle
frame of the longest run where BASE is on target and ARM is not: original | BASE result | ARM result (green truth, magenta net mask,
red cross lock, cyan lock bbox) -> draw/loss_ARM_<seq>_f<i>.jpg. Also prints the per-sequence kept3 / lock path of both arms there."""
import sys, json, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'); import sim31, net31
T31 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'
b, a, st, dom = sys.argv[1:5]; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 6
L = []
for q in sim31.seqs(dom):
    t = f"{T31}/sc/{q.replace('/', '__')}_{st}"
    jb, ja = json.load(open(f'{t}_{b}.json')), json.load(open(f'{t}_{a}.json'))
    k = lambda j: 100 * j['onvis3'] / max(j['vis3'], 1)
    if jb['vis3'] and k(ja) < k(jb) - 0.5: L.append((k(ja) - k(jb), q))
for d, q in sorted(L)[:mx]:
    t = f"{T31}/sc/{q.replace('/', '__')}_{st}"; zb, za = np.load(f'{t}_{b}.npz'), np.load(f'{t}_{a}.npz')
    m = zb['on'] & zb['vis'] & ~za['on']; idx = np.nonzero(m)[0]
    runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1); r = max(runs, key=len); i = int(r[len(r) // 2])
    pb = net31.draw(q, st, b, i, f'_tmp_b'); pa = net31.draw(q, st, a, i, f'_tmp_a')
    ib, ia = cv2.imread(pb), cv2.imread(pa); out = np.hstack([ib, ia[:, 360:]])
    cv2.putText(out, b, (364, 34), 0, 0.5, (0, 0, 255), 1); cv2.putText(out, a, (724, 34), 0, 0.5, (0, 0, 255), 1)
    p = f"{T31}/draw/loss_{a}_{st}_{q.split('/')[-1]}_f{i}.jpg"; cv2.imwrite(p, out); os.remove(pb); os.remove(pa)
    ra = [json.loads(l) for l in open(f"{T31}/out/{q.replace('/', '__')}_{st}.trk_{a}.jsonl")][i]
    rb = [json.loads(l) for l in open(f"{T31}/out/{q.replace('/', '__')}_{st}.trk_{b}.jsonl")][i]
    print(f"{q} dkept3 {d:+.1f} run {len(r)} fr at {r[0]}-{r[-1]}  {b}: {rb['st']} {rb['path']} tr {rb['tr']} | {a}: {ra['st']} {ra['path']} tr {ra['tr']}  -> {p}")
