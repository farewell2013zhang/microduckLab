import numpy as np
TAGS = ['t9b_l_s37', 't9b_l_s39', 't9b_l_s42']; TE = 4
K = ['rec', 'tru', 'real', 'O_tru', 'O_rec']
rows = []
for t in TAGS:
    z = np.load(f'ana_{t}.npz'); ex = np.load(f'../../t15/res/fkr_{t}_c0.npz')['exact']
    fi = z['ft_i']; e2 = ex[fi] & ex[fi - 1]
    pe = e2[z['px_fi']]; rot = z['ft_rot'][z['px_fi']]; lab = z['px_lab']
    rows.append((pe, rot, lab, {k: z[f'px_{k}'].astype(np.float32) for k in K}, e2, z))
pe = np.concatenate([r[0] for r in rows]); rot = np.concatenate([r[1] for r in rows]); lab = np.concatenate([r[2] for r in rows])
S = {k: np.concatenate([r[3][k] for r in rows]) for k in K}
print('exact pairs (frame and previous both at a truth body read):', sum(int(r[4].sum()) for r in rows), 'of', sum(len(r[4]) for r in rows))
for nm, msk in [('exact', pe), ('between reads', ~pe)]:
    for a, b in [(0, 0.5), (0.5, 2), (2, 5), (5, 90)]:
        m = msk & (lab == 0) & (rot >= a) & (rot < b)
        if m.sum() < 500: continue
        print(f'{nm:14s} rot {a}-{b} deg/fr n={int(m.sum()):7d} ' + ' '.join(f'{k} {100*(S[k][m] >= TE).mean():.2f}%' for k in K))
