"""t66/newwr66c.py A B OUTDIR: frames that are false / major spill in variant B but not in A (and the reverse), twin + sim final sets, from the
FRJ dumps (res/sets/frj_<set>_<V>_C12_S3+S4.json); prints the lists and draws per tag a full66 sheet original | A | B of the new B frames
(<= 12 frames per sheet)."""
import json, sys, os, subprocess, collections
A, B, OD = sys.argv[1:4]; os.makedirs(OD, exist_ok=True)
PY = '/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python'
SETS = [('fresh59', 'fresh59_cd'), ('sim', 'sim_seq'), ('sim', 'sim_held'), ('sim', 'sim_realnodev'), ('sim', 'sim_photo_old'), ('sim', 'sim_photo_gen')]
def wrong(v, k):
    d = json.load(open(f'res/sets/frj_{k}_{v}_C12_S3+S4.json')); R = {}
    for di, t, f, h, mv, sp, fl, osh in d['rows']:
        if di == 1 and (fl or sp == 'major'): R[(t, f)] = 'false' if fl else 'major'
    return R
tot = collections.Counter()
for st, k in SETS:
    a, b = wrong(A, k), wrong(B, k)
    nb = sorted(set(b) - set(a)); na = sorted(set(a) - set(b)); tot['new'] += len(nb); tot['gone'] += len(na)
    tot['newfalse'] += sum(b[x] == 'false' for x in nb); tot['gonefalse'] += sum(a[x] == 'false' for x in na)
    print(f'{k}: new in {B} {len(nb)} {[(t[-28:], f, b[(t, f)]) for t, f in nb]}')
    print(f'{k}: gone in {B} {len(na)} {[(t[-28:], f, a[(t, f)]) for t, f in na]}')
    bt = collections.defaultdict(list)
    for t, f in nb: bt[t].append(f)
    for t, fs in bt.items():
        for i in range(0, len(fs), 12):
            q = fs[i:i + 12]
            subprocess.run([PY, 'full66.py', st, t, ','.join(map(str, q)), f'out/final_{A}/{st}', f'out/final_{B}/{st}',
                            f'{OD}/new_{B}_vs_{A}_{k}_{t}_{q[0]}.jpg', A, B], check=False, stdout=subprocess.DEVNULL)
print('TOTAL', dict(tot))
