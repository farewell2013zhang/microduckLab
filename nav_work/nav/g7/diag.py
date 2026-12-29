import sys, os, math, numpy as np
src = open('lmap.py').read(); src = src.split("rows_all = {}")[0]
sys.argv = ['lmap.py']; exec(src)
seed = 8; g, h, Rm, t, th = load_grid(seed); fr = frames(seed); sp = spins(fr)
walls = [float(l.split()[1]) for l in open(f'{CAMD(seed)}/index.txt')]
SP = []
for a, b in sp:
    ms = spin_marks(fr, a, b)
    off_w = float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
    pw = np.mean([fr[k][1][:2] for k in range(a, b + 1)], 0); pm = Rm.T @ (pw - t)
    bq = np.array([m['b'] for m in ms]); SP.append(dict(pm=pm, off=off_w - th, b=bq, L=np.array([m['L'] for m in ms]), R=np.array([m['R'] for m in ms]), hit=raycast(g, h, pm, bq + off_w - th), bot=np.array([m['bot'] for m in ms])))
# consistency: same landmark seen from two nearby spins (truth), compare hit positions
for qa, qb in ((7, 8), (10, 20), (13, 3), (21, 20), (23, 1)):
    A, B = SP[qa], SP[qb]
    # predicted bearing of A's hits from B's position vs B's observed bearings (truth heading)
    ok = ~np.isnan(A['hit'][:, 0])
    beta = np.arctan2(A['hit'][ok, 1] - B['pm'][1], A['hit'][ok, 0] - B['pm'][0]) - B['off']
    comp = (np.linalg.norm(A['L'][ok][:, None] - B['L'][None], axis=2) < DE) & (np.linalg.norm(A['R'][ok][:, None] - B['R'][None], axis=2) < DE)
    d = np.abs((beta[:, None] - B['b'][None] + np.pi) % (2 * np.pi) - np.pi)
    md = np.where(comp, d, 9).min(1)
    # direct spin-to-spin (rotation only), as lm.py: same colour and bearing diff = off diff
    d2 = np.abs((A['b'][:, None] + A['off'] - B['b'][None] - B['off'] + np.pi) % (2 * np.pi) - np.pi)
    comp2 = (np.linalg.norm(A['L'][:, None] - B['L'][None], axis=2) < DE) & (np.linalg.norm(A['R'][:, None] - B['R'][None], axis=2) < DE)
    md2 = np.where(comp2, d2, 9).min(1)
    dist = np.hypot(*(A['pm'] - B['pm']))
    print(f'{qa}->{qb} dist {dist:.2f}: placed {ok.sum()}/{len(ok)}; via map within 2deg {(md < math.radians(2)).sum()}, 5deg {(md < math.radians(5)).sum()} | direct within 2deg {(md2 < math.radians(2)).sum()}, 5deg {(md2 < math.radians(5)).sum()}')
    r = np.hypot(*(A['hit'][ok] - A['pm']).T); print('   hit ranges median', np.round(np.median(r), 2), 'quartiles', np.round(np.percentile(r, [25, 75]), 2))
print('--- relaxed colour: either side within DE, or both within 2*DE')
for qa, qb in ((7, 8), (10, 20), (13, 3), (21, 20), (23, 1)):
    A, B = SP[qa], SP[qb]
    d2 = np.abs((A['b'][:, None] + A['off'] - B['b'][None] - B['off'] + np.pi) % (2 * np.pi) - np.pi)
    dl = np.linalg.norm(A['L'][:, None] - B['L'][None], axis=2); dr = np.linalg.norm(A['R'][:, None] - B['R'][None], axis=2)
    for name, comp in (('both<14', (dl < DE) & (dr < DE)), ('either<14', (dl < DE) | (dr < DE)), ('both<28', (dl < 2 * DE) & (dr < 2 * DE)), ('any colour', np.ones_like(dl, bool))):
        md = np.where(comp, d2, 9).min(1)
        print(f'{qa}->{qb} {name}: within 2deg {(md < math.radians(2)).sum()} of {len(A["b"])} / {len(B["b"])}', end=' | ')
    print()
