"""t56/a56.py: T56 tables from scr/m_TAG.pkl (m56) -> res/t56.md + res/t56.json. Measurement only.
Entries = (frame, lag, px) on static tested px, T53n-valid lag, landing point visible at k (truth, not on the mover, in frame).
Errors (half px): en = D0 - f*.n (normal, T53n flow incl. chains, before the image rotation fit); e_vec = |fl - f*| (direct DIS, direct-valid only);
r0 = D0 - mdl_e(rho_true) (static residual at the true depth with the measured pose) = en + p_rot + p_tr; r1 = D - mdl_e (after rotation fit, as T53n tests).
tau53 = sqrt(sig_k^2 + (0.25 FM)^2 + (0.3 mdl)^2); exceed = |x| > 3 tau (also with the con53 floor DMIN 2 px)."""
import pickle, json, glob, os, numpy as np
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t56'
SIG0, SIGK, REL, KAP = 0.35, 0.10, 0.25, 0.3
TAGS = ['t42v_l_s217', 't42v_l_s218', 't54d_l_s275', 't54e_l_s276', 't42v_l_s233', 't54a_l_s270']
GROUPS = [('normal (s217+s218, every 30th)', ['t42v_l_s217', 't42v_l_s218'], None), ('STILL s275', ['t54d_l_s275'], None), ('PEER s276', ['t54e_l_s276'], None)]
WINS = [('s217 3925-3965', 't42v_l_s217', 3925, 3965), ('s217 3944-3955', 't42v_l_s217', 3944, 3955), ('s233 2280-2390', 't42v_l_s233', 2280, 2390),
        ('s233 2357-2368', 't42v_l_s233', 2357, 2368), ('s270 5746-5756', 't54a_l_s270', 5746, 5756), ('s217 140-170', 't42v_l_s217', 140, 170),
        ('s217 7440-7500', 't42v_l_s217', 7440, 7500), ('s217 8826-8880', 't42v_l_s217', 8826, 8880), ('s218 2612-2678', 't42v_l_s218', 2612, 2678),
        ('s218 5255-5320', 't42v_l_s218', 5255, 5320)]
f32 = lambda a: np.asarray(a, np.float32)


def flat(rows, SL, sample_only):
    """flatten frames -> entry dict (static, valid, visible) + per-frame stats"""
    out = {k: [] for k in ('en', 'ev', 'et', 'evok', 'FM', 'fs', 'ft', 'frm', 'mdl', 'mdlt', 'r0', 'r1', 'prot', 'ptr', 'tau', 'lag', 'w', 'rotl', 'roterr',
                           'rho', 'l1', 'dbord', 'dedge', 'chn', 'r', 'conN', 'conT', 'conT0', 'D0')}
    fr = dict(nstat=0, conN=0, conT=0, conT0=0, roterr=[], trerr=[], direrr=[], w=[])
    for o in rows:
        r = o['r']
        if sample_only and r % 30: continue
        fr['nstat'] += o['nstat']; fr['conN'] += o['conN_all']; fr['conT'] += o['conT_all']; fr['conT0'] += o['conT0_all']
        fr['roterr'] += list(o['rot_err'][np.isfinite(o['rot_err'])]); fr['trerr'] += list(o['tr_err'][np.isfinite(o['tr_err'])])
        fr['direrr'] += list(o['dir_err'][np.isfinite(o['dir_err'])]); fr['w'].append(abs(o['wt']))
        st = o['stat']; v = o['val'] & ~o['occ'] & ~o['onm'] & st[None]
        g = lambda k: f32(o[k])
        en = g('en'); v &= np.isfinite(en) & np.isfinite(g('mdl'))
        li, pi = np.nonzero(v)
        if not len(li): continue
        nx, ny = g('nx')[pi], g('ny')[pi]
        fsx, fsy, ftx, fty = g('fsx')[li, pi], g('fsy')[li, pi], g('ftx')[li, pi], g('fty')[li, pi]
        ex, ey = g('ex')[li, pi], g('ey')[li, pi]; mdl = g('mdl')[li, pi]; D0 = g('D0')[li, pi]
        fsn = fsx * nx + fsy * ny; ftn = ftx * nx + fty * ny
        out['en'].append(en[li, pi]); out['ev'].append(np.hypot(ex, ey)); out['et'].append(-ex * ny + ey * nx); out['evok'].append(o['dval'][li, pi] & ~o['chn'][li, pi])
        out['FM'].append(g('FM')[li, pi]); out['fs'].append(np.hypot(fsx, fsy)); out['ft'].append(np.hypot(ftx, fty)); out['frm'].append(g('frm')[li, pi])
        out['mdl'].append(mdl); out['mdlt'].append(g('mdlt')[li, pi]); out['r0'].append(D0 - mdl); out['r1'].append(g('D')[li, pi] - mdl)
        out['prot'].append(fsn - ftn); out['ptr'].append(ftn - mdl); out['tau'].append(g('tau')[li, pi]); out['D0'].append(D0)
        L = np.array(SL)[li]; out['lag'].append(L.astype(np.int8)); out['w'].append(np.full(len(li), abs(o['wt']), np.float32))
        out['rotl'].append(o['rot_t'][li]); out['roterr'].append(o['rot_err'][li])
        for k in ('rho', 'l1', 'dbord', 'dedge', 'conN', 'conT', 'conT0'): out[k].append(f32(o[k])[pi])
        out['chn'].append(o['chn'][li, pi]); out['r'].append(np.full(len(li), r, np.int32))
    E = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}
    return E, fr


def load(tag):
    import os; fn = f"{os.environ.get('A56SCR', D + '/scr')}/m_{tag}.pkl"
    try: return pickle.load(open(fn, 'rb'))
    except FileNotFoundError: return None


def rsig(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) > 20 else np.nan


def pct(x, p):
    x = x[np.isfinite(x)]
    return np.percentile(x, p) if len(x) else np.nan


def exc(x, t, floor=False):
    thr = 3 * t if not floor else np.maximum(3 * t, 2.0)
    return np.mean(np.abs(x) > thr) if len(x) else np.nan


# ---------------- error models (fitted on the normal sample, applied everywhere)
def feats(E):
    sk = SIG0 + SIGK * np.sqrt(np.abs(E['lag'].astype(np.float32)))
    return dict(sk=sk, FM=E['FM'], aD0=np.abs(E['D0']), mdl=np.abs(E['mdl']), rotl=E['rotl'], L=np.abs(E['lag']).astype(np.float32), w=E['w'])


MODELS = {
    'T53n: sig_k, 0.25 FM, 0.3 mdl': (lambda F, p: np.sqrt(F['sk'] ** 2 + (0.25 * F['FM']) ** 2 + (0.3 * F['mdl']) ** 2), None),
    'A: a, b FM, 0.3 mdl': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * F['FM']) ** 2 + (0.3 * F['mdl']) ** 2), [np.linspace(0.05, 1.5, 30), np.linspace(0.0, 0.4, 41)]),
    'B: a, b |D0|, 0.3 mdl': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * F['aD0']) ** 2 + (0.3 * F['mdl']) ** 2), [np.linspace(0.05, 1.5, 30), np.linspace(0.0, 0.4, 41)]),
    'C: a, b FM, c rot(deg over lag), 0.3 mdl': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * F['FM']) ** 2 + (p[2] * F['rotl']) ** 2 + (0.3 * F['mdl']) ** 2),
                                                  [np.linspace(0.05, 1.5, 15), np.linspace(0.0, 0.4, 21), np.linspace(0.0, 0.2, 21)]),
    'D: a, b sqrt|L|, c FM, 0.3 mdl': (lambda F, p: np.sqrt(p[0] ** 2 + (p[1] * np.sqrt(F['L'])) ** 2 + (p[2] * F['FM']) ** 2 + (0.3 * F['mdl']) ** 2),
                                        [np.linspace(0.05, 1.5, 15), np.linspace(0.0, 0.5, 11), np.linspace(0.0, 0.4, 21)]),
}


def nll(x, s, cap=5.0):
    z2 = np.minimum((x / s) ** 2, cap ** 2)
    return np.mean(np.log(s) + 0.5 * z2)


def fit(E, x, rng):
    F = feats(E); n = len(x); idx = rng.choice(n, min(n, 300000), replace=False)
    Fs = {k: v[idx] for k, v in F.items()}; xs = x[idx]; res = {}
    import itertools
    for nm, (fn, grid) in MODELS.items():
        if grid is None: res[nm] = (None, 1.0); continue
        best = None
        for p in itertools.product(*grid):
            v = nll(xs, fn(Fs, p) + 1e-6)
            if best is None or v < best[0]: best = (v, p)
        p = best[1]
        # calibrate a scale so that 1 % of entries exceed 3 sigma (heavy tails: the Gaussian 0.27 % is not reachable cheaply)
        s = fn(Fs, p); q = np.percentile(np.abs(xs) / s, 99.0) / 3.0
        res[nm] = (p, max(q, 1e-3))
    return res


def model_tau(E, nm, prm):
    fn = MODELS[nm][0]; p, q = prm
    return fn(feats(E), p) * (q if p is not None else 1.0)


BINS = dict(
    fs=('|true flow| after the sensor prewarp f* (half px)', [0, 1, 2, 4, 8, 16, 32, 1e9]),
    frm=('|true flow| before prewarp (half px)', [0, 2, 4, 8, 16, 32, 64, 1e9]),
    FM=('measured |flow| FM (as in tau)', [0, 1, 2, 4, 8, 16, 32, 1e9]),
    ft=('|translation parallax| f*t (true rotation removed)', [0, 1, 2, 4, 8, 16, 32, 1e9]),
    lagabs=('|lag| (frames)', [0, 2.5, 4.5, 8.5, 16.5, 31]),
    w=('camera rotation rate at r (deg/s, true)', [0, 25, 50, 100, 150, 1e9]),
    rotl=('true camera rotation over the lag (deg)', [0, 2, 5, 10, 20, 40, 1e9]),
    dep=('true depth (m)', [0, 0.6, 1.5, 3, 1e9]),
    l1=('texture sqrt(lambda1)', [12, 20, 40, 80, 1e9]),
    dbord=('distance to image border (half px)', [0, 10, 20, 40, 1e9]),
    dedge=('distance to a true depth discontinuity (half px)', [0, 2.5, 5.5, 10.5, 1e9]),
)


def binvar(E, key):
    if key == 'lagabs': return np.abs(E['lag']).astype(np.float32)
    if key == 'dep': return 1.0 / np.maximum(E['rho'], 1e-3)
    return E[key]


def tables_entries(E, fits, title, L, bins=True):
    t53 = E['tau']; n = len(t53)
    if not n: L += [f'_{title}: no entries_', '']; return
    alt = {nm: model_tau(E, nm, fits[nm]) for nm in fits}
    L += [f'### {title}', '', f'entries {n} (frames {len(np.unique(E["r"]))})', '',
          '| quantity | median | p90 | p99 | robust sigma | frac > 3 tau53 | frac > max(3 tau53, 2) |', '|---|---|---|---|---|---|---|']
    ev_ok = E['evok']
    for nm, x in (('en (normal DIS err, T53n flow)', E['en']), ('vector |fl - f*| (direct)', E['ev'][ev_ok]), ('tangential err (direct)', E['et'][ev_ok]),
                  ('p_rot (pose rotation part, normal)', E['prot']), ('p_tr (pose translation part, normal)', E['ptr']),
                  ('r0 = D0 - mdl(true rho)', E['r0']), ('r1 = D - mdl(true rho) (after rot fit, tested)', E['r1'])):
        tt = t53 if len(x) == n else t53[ev_ok]
        L.append(f'| {nm} | {np.median(np.abs(x)):.2f} | {pct(np.abs(x), 90):.2f} | {pct(np.abs(x), 99):.2f} | {rsig(x):.2f} | {exc(x, tt):.4f} | {exc(x, tt, True):.4f} |')
    L += ['', f'FM median {np.median(E["FM"]):.2f} vs |f*| median {np.median(E["fs"]):.2f} (FM/|f*| median {np.median(E["FM"] / np.maximum(E["fs"], 0.3)):.2f}); '
          f'|f* raw| median {np.median(E["frm"]):.2f}; |f*t| median {np.median(E["ft"]):.2f}; tau53 median {np.median(t53):.2f}, terms median: sig_k '
          f'{np.median(SIG0 + SIGK * np.sqrt(np.abs(E["lag"]))):.2f}, 0.25 FM {np.median(0.25 * E["FM"]):.2f}, 0.3 mdl {np.median(0.3 * np.abs(E["mdl"])):.2f}', '']
    L += ['Tolerance models on en (normal DIS error; fitted on the normal group, 1 % beyond 3 sigma calibrated there):', '',
          '| model | params | scale | median 3 sigma | frac en > 3 sigma | frac r1 > 3 sigma |', '|---|---|---|---|---|---|']
    for nm, tt in alt.items():
        p, q = fits[nm]
        L.append(f'| {nm} | {"-" if p is None else ", ".join(f"{v:.3f}" for v in p)} | {q:.2f} | {3 * np.median(tt):.2f} | {exc(E["en"], tt):.4f} | {exc(E["r1"], tt):.4f} |')
    L.append('')
    if not bins: return
    mA = 'A: a, b FM, 0.3 mdl'
    for key, (lab, ed) in BINS.items():
        x = binvar(E, key)
        L += [f'By {lab}:', '', '| bin | entries | robust sig en | p99 abs en | median 3 tau53 | robust sig / tau53 | frac en > 3 tau53 | frac r1 > 3 tau53 | frac en > 3 sig(A) | median 3 sig(A) | implied REL (rsig en / median FM) |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for a, b in zip(ed[:-1], ed[1:]):
            s = (x >= a) & (x < b)
            if s.sum() < 50: continue
            en = E['en'][s]; tt = t53[s]; tA = alt[mA][s]
            L.append(f'| {a:g}-{b if b < 1e8 else "inf"} | {s.sum()} | {rsig(en):.2f} | {pct(np.abs(en), 99):.2f} | {3 * np.median(tt):.2f} | {rsig(en) / np.median(tt):.2f} | '
                     f'{exc(en, tt):.4f} | {exc(E["r1"][s], tt):.4f} | {exc(en, tA):.4f} | {3 * np.median(tA):.2f} | {rsig(en) / max(np.median(E["FM"][s]), 0.1):.3f} |')
        L.append('')
    # chained px
    for c in (False, True):
        s = E['chn'] == c
        if s.sum() > 50: L.append(f'chained flow px {c}: entries {s.sum()} robust sig en {rsig(E["en"][s]):.2f}, frac > 3 tau53 {exc(E["en"][s], t53[s]):.4f}')
    L.append('')


def goal2(E, fr, title):
    if not len(E['en']): return f'| {title} | - |'
    v = lambda x: rsig(x) ** 2
    vr0 = v(E['r0'])
    return (f'| {title} | {np.median(np.abs(E["en"])):.2f} | {np.median(np.abs(E["prot"])):.2f} | {np.median(np.abs(E["ptr"])):.2f} | {np.median(np.abs(E["r0"])):.2f} | '
            f'{np.median(np.abs(E["r1"])):.2f} | {v(E["en"]) / vr0:.2f} / {v(E["prot"]) / vr0:.2f} / {v(E["ptr"]) / vr0:.2f} | '
            f'{pct(np.array(fr["roterr"]), 50):.2f} / {pct(np.array(fr["roterr"]), 90):.2f} | {100 * pct(np.array(fr["trerr"]), 50):.2f} / {100 * pct(np.array(fr["trerr"]), 90):.2f} | '
            f'{pct(np.array(fr["direrr"]), 50):.1f} | {fr["conN"] / max(fr["nstat"], 1):.4f} | {fr["conT"] / max(fr["nstat"], 1):.4f} | {fr["conT0"] / max(fr["nstat"], 1):.4f} |')


# ---------------- goal 3: occlusion order at true depth edges
def edge_stats(edges, sample_only, fits_ok=None):
    """two families per (pair, lag), A near / B far, nu = unit(A - B):
    'ep': parallax difference along the measured epipolar direction (order cue: dm > 0 means A nearer);
    'nu': relative normal motion across the edge dn = (f_A - f_B).nu; its sign (accretion vs deletion) and the order derived from it
          (sign(dn (r.nu)) > 0 means A nearer, used where |rhat.nu| >= 0.3)."""
    K = ('npair', 'ent', 'd3', 'w3', 'sgn_ok', 'sgn_n', 'dec_any', 'wrong_any', 'poss', 'dec_poss', 'dec_emp', 'wrong_emp',
         'n_ent', 'n_d3', 'n_w3', 'n_dec', 'n_wrong', 'n_poss', 'n_dec_poss', 'n_dec_emp', 'n_wrong_emp', 'o_ent', 'o_ok', 'o_dec', 'o_wrong', 'o_theory', 'o_tn',
         'occ_bad', 'occ_n', 'vis_bad', 'vis_n')
    acc = {k: 0 for k in K}; acc.update(err=[], sig=[], nerr=[], nsig=[])
    for E in edges:
        if sample_only and E['r'] % 30: continue
        if not E.get('n'): continue
        kk = E['kok'] & E['dvA'] & E['dvB'] & ~E['occA'] & ~E['occB']
        rm = f32(E['rmag']); dm = (f32(E['gAm']) - f32(E['gBm'])) * rm; dt = (f32(E['gAt']) - f32(E['gBt'])) * rm
        L = np.abs(np.array(SLG))[:, None].astype(np.float32); sk = SIG0 + SIGK * np.sqrt(L)
        tA = np.sqrt(sk ** 2 + (0.25 * f32(E['FMA'])) ** 2); tB = np.sqrt(sk ** 2 + (0.25 * f32(E['FMB'])) ** 2); sd = np.sqrt(tA ** 2 + tB ** 2)
        ok = kk & np.isfinite(dm) & np.isfinite(dt) & (rm > 0.5)
        acc['npair'] += E['n']; acc['ent'] += int(ok.sum())
        dec = ok & (dm > 3 * sd); wr = ok & (dm < -3 * sd); acc['d3'] += int(dec.sum()); acc['w3'] += int(wr.sum())
        acc['sgn_n'] += int((ok & (dm != 0)).sum()); acc['sgn_ok'] += int((ok & (dm > 0)).sum())
        acc['err'] += list((dm - dt)[ok]); acc['sig'] += list(dt[ok])
        if EMP[0] is not None:
            de = ok & (dm > EMP[0]); we = ok & (dm < -EMP[0]); acc['dec_emp'] += int((de.any(0) & ~we.any(0)).sum()); acc['wrong_emp'] += int(we.any(0).sum())
        acc['dec_any'] += int((dec.any(0) & ~wr.any(0)).sum()); acc['wrong_any'] += int(wr.any(0).sum())
        poss = (ok & (dt >= 1.0)).any(0); acc['poss'] += int(poss.sum()); acc['dec_poss'] += int((poss & dec.any(0) & ~wr.any(0)).sum())
        # nu family
        if 'fAxm' in E:
            nx = f32(E['ax']) - f32(E['bx']); ny = f32(E['ay']) - f32(E['by']); nn = np.hypot(nx, ny) + 1e-9; nx, ny = nx / nn, ny / nn
            dnm = (f32(E['fAxm']) - f32(E['fBxm'])) * nx + (f32(E['fAym']) - f32(E['fBym'])) * ny
            dnt = (f32(E['fAxt']) - f32(E['fBxt'])) * nx + (f32(E['fAyt']) - f32(E['fByt'])) * ny
            okn = kk & np.isfinite(dnm) & np.isfinite(dnt); acc['n_ent'] += int(okn.sum())
            acc['nerr'] += list((dnm - dnt)[okn]); acc['nsig'] += list(np.abs(dnt[okn]))
            big = okn & (np.abs(dnm) > 3 * sd); c_ = big & (np.sign(dnm) == np.sign(dnt)); w_ = big & (np.sign(dnm) != np.sign(dnt))
            acc['n_d3'] += int(c_.sum()); acc['n_w3'] += int(w_.sum())
            acc['n_dec'] += int((c_.any(0) & ~w_.any(0)).sum()); acc['n_wrong'] += int(w_.any(0).sum())
            pn = (okn & (np.abs(dnt) >= 1.0)).any(0); acc['n_poss'] += int(pn.sum()); acc['n_dec_poss'] += int((pn & c_.any(0) & ~w_.any(0)).sum())
            if EMPN[0] is not None:
                be = okn & (np.abs(dnm) > EMPN[0]); ce = be & (np.sign(dnm) == np.sign(dnt)); we = be & (np.sign(dnm) != np.sign(dnt))
                acc['n_dec_emp'] += int((ce.any(0) & ~we.any(0)).sum()); acc['n_wrong_emp'] += int(we.any(0).sum())
            # order from dn: needs the translation to have a component across the edge
            rx, ry = f32(E['rx']), f32(E['ry']); rn = (rx * nx + ry * ny) / (np.hypot(rx, ry) + 1e-9)
            oko = okn & (np.abs(rn) >= 0.3); acc['o_ent'] += int(oko.sum())
            th = oko & (np.abs(dnt) >= 1.0); acc['o_tn'] += int(th.sum()); acc['o_theory'] += int((th & (dnt * rn > 0)).sum())
            od = oko & (np.abs(dnm) > 3 * sd); oc = od & (dnm * rn > 0); ow = od & (dnm * rn < 0)
            acc['o_dec'] += int((oc.any(0) & ~ow.any(0)).sum()); acc['o_wrong'] += int(ow.any(0).sum()); acc['o_ok'] += int(oko.any(0).sum())
        # accretion / deletion on the far side B: truth B hidden at k while A visible (= covered by the near side) vs B visible
        bad = ~E['dvB'] | (f32(E['phB']) >= 28)
        oc = E['kok'] & E['occB'] & ~E['occA']; vi = E['kok'] & ~E['occB'] & ~E['occA']
        acc['occ_bad'] += int((bad & oc).sum()); acc['occ_n'] += int(oc.sum()); acc['vis_bad'] += int((bad & vi).sum()); acc['vis_n'] += int(vi.sum())
    return acc


SLG = None
EMP = [None]
EMPN = [None]


def main():
    global SLG
    rng = np.random.default_rng(56)
    data = {t: load(t) for t in TAGS}
    SLG = next(d['SL'] for d in data.values() if d)
    L = ['# T56: measured flow vs TRUE static flow (twin), tolerance honesty, pose vs DIS error, occlusion order (a56.py)', '',
         'Static tested px (tex, >= 4 valid lags, true depth finite, truth mover dilated 4 px excluded), lag entries whose true landing point is visible at k. '
         'Half-res px. en = normal error of the T53n flow (D0, chains included) vs the true flow prewarped with the SAME measured-pose homography (pure flow error). '
         'tau53 = sqrt(sig_k^2 + (0.25 FM)^2 + (0.3 mdl)^2). r1 = what T53n tests at the true gain (after the image rotation fit).', '']
    # fit on the normal sample
    En, frn = flat(sum([data[t]['rows'] for t in GROUPS[0][1] if data[t]], []), SLG, True)
    if not len(En['en']):   # (test runs only) no normal sample: fit on everything available
        En, frn = flat(sum([d['rows'] for d in data.values() if d], []), SLG, False)
    fits = fit(En, En['en'], rng)
    J = dict(fits={k: [None if v[0] is None else list(map(float, v[0])), float(v[1])] for k, v in fits.items()})
    L += ['## 1. Flow error vs truth, tolerance coverage', '']
    G2 = ['| set | med abs en | med abs p_rot | med abs p_tr | med abs r0 | med abs r1 | var share en / p_rot / p_tr (of r0) | rot err deg med/p90 | trans err cm med/p90 | trans dir err deg med | T53n static con rate | con at true rho (D) | con at true rho (D0) |',
          '|' + '---|' * 13]
    for nm, tags, _ in GROUPS:
        rows = sum([data[t]['rows'] for t in tags if data[t]], [])
        E, fr = flat(rows, SLG, True); tables_entries(E, fits, nm, L); G2.append(goal2(E, fr, nm))
    L += ['## 1b. Failure windows and tune spots (all frames of the window)', '']
    for nm, tag, a, b in WINS:
        if not data[tag]: continue
        rows = [o for o in data[tag]['rows'] if a <= o['r'] <= b]
        E, fr = flat(rows, SLG, False); tables_entries(E, fits, nm, L, bins=(nm in ('s217 3944-3955', 's233 2357-2368', 's270 5746-5756')))
        G2.append(goal2(E, fr, nm))
    L += ['## 2. Pose error vs DIS error (static residual at the TRUE depth, normal component)', '',
          'r0 = en + p_rot + p_tr. p_rot = (f* - f*t).n: rotation error of the sensor pose (pose45 e) left after the pre-warp; p_tr = f*t.n - mdl_e: translation error. '
          'var share = (robust sigma of the part / robust sigma of r0)^2 (parts are not exactly independent). con rates: fraction of ALL static tested px that T53n flags '
          '(neighbour-constrained gain), and the flag at the true gain on D (after rot fit) / D0 (before).', ''] + G2 + ['']
    # goal 3
    emp_err = []
    for t in ('t42v_l_s217', 't42v_l_s218'):
        if data[t]: a = edge_stats(data[t]['edges'], True); emp_err += a['err']
    EMP[0] = 3 * rsig(np.array(emp_err, np.float32)) if emp_err else None
    nerr = []
    for t in ('t42v_l_s217', 't42v_l_s218'):
        if data[t]: nerr += edge_stats(data[t]['edges'], True)['nerr']
    EMPN[0] = 3 * rsig(np.array(nerr, np.float32)) if nerr else None
    L += ['## 3. Occlusion order at TRUE static depth edges', '',
          'Pairs: A = near side, B = far side, 3 px across a true depth edge (inverse depth ratio >= 1.3 between A and B), static, both direct-valid and visible at k. '
          'dm / dt = measured / true difference of the parallax along the measured epipolar direction (px, A minus B; >0 = A nearer, i.e. the correct order). '
          'decided at 3 tau53: dm > 3 sqrt(tauA^2 + tauB^2) (correct) or < -3 (wrong) on a lag; per pair: any lag correct and no lag wrong. '
          f'empirical threshold (3 x robust sigma of dm - dt on the normal sample) = {EMP[0] if EMP[0] is not None else float("nan"):.2f} px. '
          '"possible" = some lag has true dt >= 1 px. Accretion/deletion: far-side B hidden at k by the near side (truth) vs measured bad (direct invalid or photo >= 28).', '',
          '| set | pairs | lag entries | median true dt (px) | robust sig dm-dt | p90 abs(dm-dt) | entries correct / wrong at 3 tau53 | sign(dm) correct (all entries) | pairs decided correct (3 tau53) | pairs with a wrong decision | possible pairs | decided among possible | pairs decided (empirical thr) / wrong | P(bad, B covered) | P(bad, B visible) |',
          '|' + '---|' * 15]
    NUTAB = []
    sets = [(nm, tags, None, None, True) for nm, tags, _ in GROUPS] + [(nm, [tag], a, b, False) for nm, tag, a, b in WINS]
    for nm, tags, a, b, so in sets:
        acc = None
        for t in tags:
            if not data[t]: continue
            ed = data[t]['edges'] if a is None else [e for e in data[t]['edges'] if a <= e['r'] <= b]
            x = edge_stats(ed, so)
            if acc is None: acc = x
            else:
                for k in acc: acc[k] = acc[k] + x[k]
        if not acc or not acc['ent']: L.append(f'| {nm} | - |'); NUTAB.append((nm, None)); continue
        err = np.array(acc['err'], np.float32); sg = np.array(acc['sig'], np.float32)
        L.append(f'| {nm} | {acc["npair"]} | {acc["ent"]} | {np.median(sg):.2f} | {rsig(err):.2f} | {pct(np.abs(err), 90):.2f} | {acc["d3"] / acc["ent"]:.3f} / {acc["w3"] / acc["ent"]:.3f} | '
                 f'{acc["sgn_ok"] / max(acc["sgn_n"], 1):.3f} | {acc["dec_any"] / max(acc["npair"], 1):.3f} | {acc["wrong_any"] / max(acc["npair"], 1):.3f} | '
                 f'{acc["poss"] / max(acc["npair"], 1):.3f} | {acc["dec_poss"] / max(acc["poss"], 1):.3f} | {acc["dec_emp"] / max(acc["npair"], 1):.3f} / {acc["wrong_emp"] / max(acc["npair"], 1):.3f} | '
                 f'{acc["occ_bad"] / max(acc["occ_n"], 1):.3f} ({acc["occ_n"]}) | {acc["vis_bad"] / max(acc["vis_n"], 1):.3f} |')
        NUTAB.append((nm, acc)); J[f'edges {nm}'] = {k: (v if not isinstance(v, list) else len(v)) for k, v in acc.items()}
    L += ['', 'Relative NORMAL motion across the edge, dn = (f_A - f_B).nu (nu = unit A - B, towards the near side). sign decided at 3 tau53 (correct = same sign as truth); '
          f'empirical threshold 3 x robust sigma (dn_m - dn_t) on the normal sample = {EMPN[0] if EMPN[0] is not None else float("nan"):.2f} px. '
          'Order from dn: A nearer iff dn (rhat.nu) > 0 (pure translation), used where |rhat.nu| >= 0.3; "theory" = fraction of true dn (>= 1 px) whose sign gives the right order.', '',
          '| set | lag entries | median abs true dn | robust sig dn_m - dn_t | entries sign correct / wrong at 3 tau53 | pairs sign decided correct / with wrong | possible pairs (some abs dn_t >= 1) | decided among possible | pairs decided (emp thr) / wrong | order: pairs usable | order theory | order decided correct / wrong (of all pairs) |',
          '|' + '---|' * 12]
    for nm, acc in NUTAB:
        if not acc or not acc['n_ent']: L.append(f'| {nm} | - |'); continue
        ne = np.array(acc['nerr'], np.float32); ns = np.array(acc['nsig'], np.float32); P_ = max(acc['npair'], 1)
        L.append(f'| {nm} | {acc["n_ent"]} | {np.median(ns):.2f} | {rsig(ne):.2f} | {acc["n_d3"] / acc["n_ent"]:.3f} / {acc["n_w3"] / acc["n_ent"]:.3f} | '
                 f'{acc["n_dec"] / P_:.3f} / {acc["n_wrong"] / P_:.3f} | {acc["n_poss"] / P_:.3f} | {acc["n_dec_poss"] / max(acc["n_poss"], 1):.3f} | '
                 f'{acc["n_dec_emp"] / P_:.3f} / {acc["n_wrong_emp"] / P_:.3f} | {acc["o_ok"] / P_:.3f} | {acc["o_theory"] / max(acc["o_tn"], 1):.3f} | {acc["o_dec"] / P_:.3f} / {acc["o_wrong"] / P_:.3f} |')
    open(os.environ.get('A56OUT', f'{D}/res/t56.md'), 'w').write('\n'.join(L) + '\n'); json.dump(J, open(os.environ.get('A56OUT', f'{D}/res/t56.md').replace('.md', '.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
