"""t45b/tracker45b.py: tracker-level estimate of a per-birth verdict on the c3m3 birth lists of births45b.py.

summarize(births, verdicts, recs=None, name='') with births = list from out/births_SET.json, verdicts = dict birth key ('seq|lock_id')
-> 'ok' (move) / 'rej' (still) / 'unk' (cannot tell) / 'none' (not run); missing key = 'none'. recs = out/recs_SET.json (per recording
totals) - needed for the fk / AW change. Model: a rejected birth drops ALL frames of that lock (its on-target frames leave the fk / kept3
numerators, its tracked frames leave trk and AW); 'ok', 'unk', 'none' keep the lock = baseline. No replacement lock and no earlier
relock are modelled (offline upper/lower-bound style, as reading T43's birth gating without re-running the tracker).
Prints: wrong births rejected %, right births wrongly rejected %, right births delayed (unk) %, not testable (not standing), and kept3 /
fk / fk2 / AW/trk change vs c3m3, rec-mean (with recording bootstrap 95 % CI) and pooled. Returns a dict with the numbers.
CLI: python tracker45b.py [SET ...] runs the self-test (dummy verdicts: all 'unk' -> zero change; 'rej' on every wrong birth -> AW drop)."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; OUT = f'{N}/t45b/out'
SETS = ['twin_new', 'twin_old', 'sim_photo', 'sim_simreal', 'sim_simrec', 'sim_style', 'sim_t13c', 'sim_long']


def load(SET):
    return json.load(open(f'{OUT}/births_{SET}.json')), json.load(open(f'{OUT}/recs_{SET}.json'))


def _metrics(r, d=None):
    d = d or dict(k3on=0, fkon=0, fk2on=0, trk=0, aw=0)
    pc = lambda a, b: 100.0 * a / b if b > 0 else np.nan
    return dict(kept3=pc(r['k3on'] - d['k3on'], r['k3']), fk=pc(r['fkon'] - d['fkon'], r['fk']), fk2=pc(r['fk2on'] - d['fk2on'], r['fk2']),
                aw=pc(r['aw'] - d['aw'], r['trk'] - d['trk']))


def summarize(births, verdicts, recs=None, name='', quiet=False):
    V = {b['key']: verdicts.get(b['key'], 'none') for b in births}
    R = [b for b in births if b['label'] == 'right']; W = [b for b in births if b['label'] == 'wrong']
    sh = lambda L, v: (100.0 * sum(V[b['key']] == v for b in L) / len(L)) if L else np.nan
    res = dict(n=len(births), n_right=len(R), n_wrong=len(W), wrong_rej=sh(W, 'rej'), right_rej=sh(R, 'rej'), right_unk=sh(R, 'unk'),
               wrong_unk=sh(W, 'unk'), not_standing=sum(not b['standing'] for b in births),
               not_standing_right=sum(not b['standing'] for b in R), not_standing_wrong=sum(not b['standing'] for b in W),
               tested=sum(V[b['key']] != 'none' for b in births))
    lines = [f"{name}: births {len(births)} (right {len(R)} wrong {len(W)}) tested {res['tested']} | wrong rejected {res['wrong_rej']:.1f} % "
             f"(unk {res['wrong_unk']:.1f}) | right wrongly rejected {res['right_rej']:.1f} % | right delayed (unk) {res['right_unk']:.1f} % | "
             f"not standing {res['not_standing']} (right {res['not_standing_right']} wrong {res['not_standing_wrong']})"]
    if recs:
        D = {s: dict(k3on=0, fkon=0, fk2on=0, trk=0, aw=0) for s in recs}
        for b in births:
            if V[b['key']] == 'rej' and b['seq'] in D:
                d = D[b['seq']]; d['k3on'] += b['n_k3_on']; d['fkon'] += b['n_fk_on']; d['fk2on'] += b['n_fk2_on']; d['trk'] += b['n_trk']; d['aw'] += b['n_aw']
        keys = list(recs); rng = np.random.default_rng(0); cells = []
        sumr = {k: sum(recs[s][k] for s in keys) for k in ('k3', 'k3on', 'fk', 'fkon', 'fk2', 'fk2on', 'trk', 'aw')}
        sumd = {k: sum(D[s][k] for s in keys) for k in ('k3on', 'fkon', 'fk2on', 'trk', 'aw')}
        pb, pa = _metrics(sumr), _metrics(sumr, sumd)
        for m in ('kept3', 'fk', 'fk2', 'aw'):
            dd = np.array([_metrics(recs[s], D[s])[m] - _metrics(recs[s])[m] for s in keys], float); dd = dd[~np.isnan(dd)]
            bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)] if len(dd) else [np.nan]
            res[m] = dict(rec_mean=float(dd.mean()) if len(dd) else np.nan, ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
                          pooled_base=pb[m], pooled_arm=pa[m], pooled_diff=pa[m] - pb[m])
            cells.append(f"{'AW/trk' if m == 'aw' else m} {res[m]['rec_mean']:+.2f} [{res[m]['ci'][0]:+.2f},{res[m]['ci'][1]:+.2f}] pooled {pb[m]:.1f}->{pa[m]:.1f} ({pa[m] - pb[m]:+.2f})")
        lines.append('   vs c3m3 rec-mean [CI] / pooled: ' + ' | '.join(cells))
    if not quiet: print('\n'.join(lines))
    return res


if __name__ == '__main__':
    for SET in sys.argv[1:] or SETS:
        B, RC = load(SET)
        r0 = summarize(B, {b['key']: 'unk' for b in B}, RC, f'{SET} [all unk]')
        assert all(abs(r0[m]['pooled_diff']) < 1e-9 for m in ('kept3', 'fk', 'aw'))
        summarize(B, {b['key']: 'rej' for b in B if b['label'] == 'wrong'}, RC, f'{SET} [rej all wrong]')
        summarize(B, {b['key']: ('rej' if b['label'] == 'wrong' else 'ok') for b in B if b['standing']}, RC, f'{SET} [oracle on standing only]')
