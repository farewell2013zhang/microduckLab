import numpy as np, re
TAGS = ['t9b_l_s37', 't9b_l_s39', 't9b_l_s42']; TE = 4
XML = open('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/apartment.xml').read()
mref = {m: float(r) for m, r in re.findall(r'<material name="(\w+)"[^>]*reflectance="([\d.]+)"', XML)}
gmat = {g: m for g, m in re.findall(r'<geom name="(\w+)"[^>]*material="(\w+)"', XML)}
gmat.update({g: m for m, g in re.findall(r'<geom[^>]*material="(\w+)"[^>]*name="(\w+)"', XML)})
acc = {}
for t in TAGS:
    z = np.load(f'ana_{t}.npz'); D = np.load(f'depth_{t}.npz'); gn = D['gnames']; di = {int(i): j for j, i in enumerate(D['i'])}
    G = np.concatenate([D['geom'][di[int(i)]][1::3, 1::3].ravel() for i in z['ft_i']])
    ref = np.array([mref.get(gmat.get(s.split('/')[-1], ''), 0.0) for s in gn] + [0.0])[G]
    lab = z['px_lab']; cls = z['px_cls']; rot = z['ft_rot'][z['px_fi']]
    for k in ('rec', 'tru', 'O_tru'):
        s = z[f'px_{k}'].astype(np.float32)
        for r0, r1 in [(0, 0.015), (0.015, 0.045), (0.045, 0.2)]:
            m = (lab == 0) & (cls == 0) & (ref >= r0) & (ref < r1)
            for nm, mm in [('slow', m & (rot < 2)), ('fast', m & (rot >= 2))]:
                a = acc.setdefault((k, r0, nm), [0, 0]); a[0] += int((s[mm] >= TE).sum()); a[1] += int(mm.sum())
for (k, r0, nm), (a, n) in sorted(acc.items()):
    print(f'floor reflectance>={r0} {nm} rot: {k} {100 * a / max(n, 1):.2f}% of {n}')
