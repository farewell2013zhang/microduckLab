# rules.py NPZ: zone labels as vnav tof::project (true pose, level), L1 (clean) or L3 ToF error, votes per 5 cm
# world cell, drop rule variants; false drop = drop cell centre > 10 cm from the true drop area.
import sys, numpy as np, cv2
T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, drop, tr, tx0, ty0 = T['occ'].astype(bool), T['drop'].astype(bool), float(T['res']), float(T['x0']), float(T['y0'])
dtd = cv2.distanceTransform((~drop).astype(np.uint8), cv2.DIST_L2, 5) * tr
Z = np.load(sys.argv[1]); O, D, R = Z['O'], Z['D'], Z['R']
S = 0.05
def label(err, seed):
    rng = np.random.default_rng(seed)
    h = O[:, 2:3]; down = -D[:, :, 2]
    rf = np.where(down > 1e-3, h / np.maximum(down, 1e-9), np.inf)
    valid = (R >= 0) & (R <= 4.0)
    r = np.where(valid, R + rng.normal(0, 0.003 + 0.005 * np.maximum(R, 0)), 0)
    lostinj = np.zeros_like(valid); wronginj = np.zeros_like(valid)
    if err:
        u = rng.random(R.shape)
        lostinj = u < 0.05; wronginj = (u >= 0.05) & (u < 0.08)
        r = np.where(wronginj, 0.1 + 1.9 * rng.random(R.shape), np.where(valid, r + 0.03 * rng.normal(size=R.shape), r))
        r = np.maximum(r, 0.001)
        valid = (valid | wronginj) & ~lostinj
    lab = np.zeros(R.shape, np.int8)  # 0 none, 1 floor, 2 hit, 3 drop_lost, 4 drop_far
    canf = rf <= 1.0
    lab[~valid & canf] = 3
    flo = valid & (down > 0) & (r * down >= h * 0.85)
    far = flo & canf & (r > rf * 1.3 + 0.05)
    lab[far] = 4; lab[flo & ~far] = 1
    hit = valid & ~flo
    xy_hit = O[:, None, :2] + r[..., None] * D[:, :, :2]
    hor = np.hypot(*(xy_hit - O[:, None, :2]).transpose(2, 0, 1))
    lab[hit & (hor >= 0.10) & ((O[:, None, 2] + r * D[:, :, 2]) > 0.02)] = 2  # obstacles (low hits ignored here)
    xy_f = O[:, None, :2] + np.where(np.isfinite(rf), rf, 0)[..., None] * D[:, :, :2]
    xy = np.where((lab == 3)[..., None] | (lab == 4)[..., None], xy_f, xy_hit)
    tag = np.where(lostinj, 1, np.where(wronginj, 2, 0))
    return lab, xy, tag
def cells(lab, xy, tag):
    k = lab > 0
    ij = np.floor(xy[k] / S).astype(int); L = lab[k]; tg = tag[k]
    keys, inv = np.unique(ij, axis=0, return_inverse=True); inv = inv.ravel()
    c = np.zeros((len(keys), 6), int)  # floor, obst, drop_lost, drop_far, drop_from_injected_lost, drop_from_injected_wrong
    np.add.at(c[:, 0], inv, L == 1); np.add.at(c[:, 1], inv, L == 2); np.add.at(c[:, 2], inv, L == 3); np.add.at(c[:, 3], inv, L == 4)
    np.add.at(c[:, 4], inv, (L >= 3) & (tg == 1)); np.add.at(c[:, 5], inv, (L >= 3) & (tg == 2))
    return keys, c
def truth_d(keys):
    x = (keys[:, 0] + .5) * S; y = (keys[:, 1] + .5) * S
    ii = np.clip(((x - tx0) / tr).astype(int), 0, drop.shape[1] - 1); jj = np.clip(((y - ty0) / tr).astype(int), 0, drop.shape[0] - 1)
    return dtd[jj, ii], drop[jj, ii]
def cluster_keep(keys, m, minc):
    if not m.any(): return m
    i0, j0 = keys.min(0); w, hh = keys.max(0) - keys.min(0) + 1
    im = np.zeros((hh, w), np.uint8); im[keys[m, 1] - j0, keys[m, 0] - i0] = 1
    n, lb, st, _ = cv2.connectedComponentsWithStats(im, connectivity=8)
    big = st[:, cv2.CC_STAT_AREA] >= minc; big[0] = False
    return m & big[lb[keys[:, 1] - j0, keys[:, 0] - i0]]
def report(name, keys, c, dropm):
    dd, intrue = truth_d(keys)
    obst = (c[:, 1] >= 2) & (2 * c[:, 1] >= c[:, 0])
    dm = dropm & ~obst
    fal = dm & (dd > 0.10); hole = intrue & ((c[:, :4].sum(1)) > 0)
    print(f'  {name:34s} drop cells {dm.sum():4d}  false(>10cm) {fal.sum():4d}  true hole cells seen {hole.sum()} marked {100*(dm & hole).sum()/max(hole.sum(),1):.0f}%  '
          f'drop >10cm outside but <=25cm {(dm & (dd>0.10) & (dd<=0.25)).sum()}')
    return fal
for err in (0, 1):
    lab, xy, tag = label(err, 1)
    keys, c = cells(lab, xy, tag)
    print(f'== {sys.argv[1]} {"L3 ToF error" if err else "no ToF error (L1/L2)"}: zone share lost-drop {(lab==3).mean()*100:.2f}% far-drop {(lab==4).mean()*100:.2f}%')
    dv = c[:, 2] + c[:, 3]
    fal = report('now: drop>=2 & drop>floor', keys, c, (dv >= 2) & (dv > c[:, 0]))
    dd, _ = truth_d(keys)
    f = fal
    if f.any():
        print(f'    false cells: votes floor {c[f,0].sum()} drop_lost {c[f,2].sum()} drop_far {c[f,3].sum()} (from injected lost {c[f,4].sum()}, injected wrong {c[f,5].sum()}); floor votes per false cell median {np.median(c[f,0])}')
    t = dd <= 0.0
    print(f'    true hole cells: drop_lost {c[t,2].sum()} drop_far {c[t,3].sum()} floor {c[t,0].sum()}')
    report('lost zones not drop evidence', keys, c, (c[:, 3] >= 2) & (c[:, 3] > c[:, 0]))
    report('drop>=3 & drop>2*floor', keys, c, (dv >= 3) & (dv > 2 * c[:, 0]))
    report('now + drop clusters>=4 cells', keys, c, cluster_keep(keys, (dv >= 2) & (dv > c[:, 0]), 4))
    report('drop share >=50% of floor+drop & >=3', keys, c, (dv >= 3) & (dv >= c[:, 0]))
