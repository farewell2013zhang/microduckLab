"""t56/x56.py: extra analysis (after a56) -> res/t56_extra.md.
(1) CORE error models (NLL with z capped at 5, no 1 % calibration) on the normal sample: core sigma and outlier rate (|en| > 3 sigma_core),
    with prediction-side terms only (rotation over the lag from the sensor, lag, predicted parallax) vs measured |flow| terms;
    detectability limit: a pure mover against zero parallax has |D| <= FM, so a tolerance 3 b FM with b >= 1/3 can never flag it.
(2) occlusion order with ALL lags of a pair combined: z = sum_k s_k dn_k / (sigma sqrt(n)) (s_k = sign(rhat.nu)), sigma = empirical normal sigma;
    errors of one pair across lags are NOT independent, so this is an optimistic bound."""
import numpy as np, itertools, a56
rng = np.random.default_rng(5)
L = ['# T56 extra (x56.py)', '']
data = {t: a56.load(t) for t in ('t42v_l_s217', 't42v_l_s218', 't54e_l_s276', 't54a_l_s270', 't42v_l_s233')}
a56.SLG = data['t42v_l_s217']['SL']
E, _ = a56.flat(data['t42v_l_s217']['rows'] + data['t42v_l_s218']['rows'], a56.SLG, True)
F = a56.feats(E); n = len(E['en']); idx = rng.choice(n, 400000, replace=False); Fs = {k: v[idx] for k, v in F.items()}; x = E['en'][idx]
M = {'A core: a, b FM': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * F['FM']) ** 2 + (0.3 * F['mdl']) ** 2), [np.linspace(0.02, 1, 50), np.linspace(0, 0.4, 41)]),
     'E core: a, b rot(deg over lag) [sensor]': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * F['rotl']) ** 2 + (0.3 * F['mdl']) ** 2), [np.linspace(0.02, 1, 50), np.linspace(0, 0.3, 61)]),
     'G core: a, b rot, c |mdl| [prediction only]': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * F['rotl']) ** 2 + (p[2] * F['mdl']) ** 2), [np.linspace(0.02, 1, 25), np.linspace(0, 0.3, 31), np.linspace(0, 0.5, 26)]),
     'C core: a, b FM, c rot': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * F['FM']) ** 2 + (p[2] * F['rotl']) ** 2 + (0.3 * F['mdl']) ** 2), [np.linspace(0.02, 1, 25), np.linspace(0, 0.3, 31), np.linspace(0, 0.3, 31)])}
L += ['## (1) core error models (normal sample, every 30th frame of s217+s218)', '',
      '| model | params | median 3 sigma (normal) | outlier rate en > 3 sigma (normal) | median 3 sigma / outlier rate s217 3944-3955 | s270 5746-5756 | PEER s276 |', '|---|---|---|---|---|---|---|']
W = {}
for nm, tag, a, b in (('s217', 't42v_l_s217', 3944, 3955), ('s270', 't54a_l_s270', 5746, 5756)):
    W[nm] = a56.flat([o for o in data[tag]['rows'] if a <= o['r'] <= b], a56.SLG, False)[0]
W['PEER'] = a56.flat(data['t54e_l_s276']['rows'], a56.SLG, True)[0]
for nm, (fn, grid) in M.items():
    best = None
    for p in itertools.product(*grid):
        v = a56.nll(x, fn(Fs, p) + 1e-6)
        if best is None or v < best[0]: best = (v, p)
    p = best[1]; s = fn(F, p)
    cells = []
    for w in ('s217', 's270', 'PEER'):
        sw = fn(a56.feats(W[w]), p); cells.append(f'{3 * np.median(sw):.2f} / {np.mean(np.abs(W[w]["en"]) > 3 * sw):.4f}')
    L.append(f'| {nm} | {", ".join(f"{q:.3f}" for q in p)} | {3 * np.median(s):.2f} | {np.mean(np.abs(E["en"]) > 3 * s):.4f} | ' + ' | '.join(cells) + ' |')
for w, EW in (('normal', E), ('s217 3944-3955', W['s217']), ('s270', W['s270']), ('PEER', W['PEER'])):
    L.append(f'\n{w}: T53n 3 x 0.25 = 0.75 FM: a static-scene-free mover is flaggable only where |D - mdl| > 0.75 FM; share of entries with |D0| > 0.75 FM (normal-dominant flow): '
             f'{np.mean(np.abs(E["D0"] if w == "normal" else EW["D0"]) > 0.75 * (E["FM"] if w == "normal" else EW["FM"])):.3f}; outliers |en| > 2 px: {np.mean(np.abs(EW["en"]) > 2):.4f}, > 5 px: {np.mean(np.abs(EW["en"]) > 5):.4f}')
# (2) multi-lag pair aggregation
L += ['', '## (2) occlusion order, all lags of a pair combined (optimistic: lags treated as independent)', '',
      '| set | pairs with >= 3 usable lags | sigma (emp, normal) | decided correct at z > 3 | decided wrong at z < -3 | correct at z > 5 | wrong at z < -5 |', '|---|---|---|---|---|---|---|']
def pairs(edges, so, sig):
    zs = []
    for e in edges:
        if so and e['r'] % 30: continue
        if not e.get('n') or 'fAxm' not in e: continue
        f = lambda k: e[k].astype(np.float32)
        kk = e['kok'] & e['dvA'] & e['dvB'] & ~e['occA'] & ~e['occB']
        nx = f('ax') - f('bx'); ny = f('ay') - f('by'); nn = np.hypot(nx, ny) + 1e-9; nx, ny = nx / nn, ny / nn
        dnm = (f('fAxm') - f('fBxm')) * nx + (f('fAym') - f('fBym')) * ny
        rn = (f('rx') * nx + f('ry') * ny) / (np.hypot(f('rx'), f('ry')) + 1e-9)
        ok = kk & np.isfinite(dnm) & (np.abs(rn) >= 0.3); m = ok.sum(0)
        z = np.where(ok, np.sign(rn) * dnm, 0).sum(0) / (sig * np.sqrt(np.maximum(m, 1)))
        zs += list(z[m >= 3])
    return np.array(zs)
sig = 0.46
for nm, tags, a, b, so in (('normal', ['t42v_l_s217', 't42v_l_s218'], None, None, True), ('PEER s276', ['t54e_l_s276'], None, None, True),
                           ('s217 3944-3955', ['t42v_l_s217'], 3944, 3955, False), ('s233 2357-2368', ['t42v_l_s233'], 2357, 2368, False),
                           ('s270 5746-5756', ['t54a_l_s270'], 5746, 5756, False)):
    z = np.concatenate([pairs([e for e in data[t]['edges'] if a is None or a <= e['r'] <= b], so, sig) for t in tags])
    L.append(f'| {nm} | {len(z)} | {sig} | {np.mean(z > 3):.3f} | {np.mean(z < -3):.3f} | {np.mean(z > 5):.3f} | {np.mean(z < -5):.3f} |')
open(f'{a56.D}/res/t56_extra.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
