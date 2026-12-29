"""independent T5 review: whole-run and follow-goal in-view seconds, follow-goal seconds, losses, give-ups, t5d vs t4d"""
import json, sys, numpy as np
R5 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/'
R4 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t4/runs/'
def stats(fn):
    T = []; IV = []; K = []; LK = []; GU = 0; ON = []; MV = []
    prev_g = 0
    for l in open(fn):
        r = json.loads(l); f = r.get('follow') or {}
        T.append(r['sim_t']); IV.append(bool(f.get('in_view'))); K.append(f.get('kind')); ON.append(bool(f.get('on')))
        MV.append(f.get('mover_w'))
        g = f.get('n_giveup', prev_g); prev_g = g
    T = np.array(T); dt = np.clip(np.diff(T, append=T[-1]), 0, 0.5)
    IV = np.array(IV); fol = np.array([k == 'follow' for k in K]); ON = np.array(ON)
    a = np.argmax(ON) if ON.any() else len(T)
    win = np.arange(len(T)) >= a
    # losses: in-view gaps inside window
    los = []; last = None
    for i in range(a, len(T)):
        if IV[i]:
            if last is not None and T[i] - last > 10: los.append(T[i] - last)
            last = T[i]
    return dict(total=dt.sum(), win=(dt * win).sum(), fol=(dt * fol).sum(), iv_all=(dt * IV).sum(), iv_win=(dt * IV * win).sum(),
                iv_fol=(dt * IV * fol).sum(), giveup=prev_g, kinds=K, t_end=T[-1], loss10_closed=len(los))
rows = []
for mv in 'lu':
    for s in range(8, 14):
        a = stats(f'{R4}t4d_{mv}_s{s}.jsonl'); b = stats(f'{R5}t5d_{mv}_s{s}.jsonl')
        rows.append((f'{mv}_s{s}', a, b))
print('run | t4d: total win fol | iv_all iv_fol | fol% iv/fol% iv/win% gu || t5d: total win fol | iv_all iv_fol | iv/fol% iv/win% gu')
S = {k: [0, 0] for k in ['total', 'win', 'fol', 'iv_all', 'iv_win', 'iv_fol', 'giveup']}
for n, a, b in rows:
    for k in S: S[k][0] += a[k]; S[k][1] += b[k]
    print(f"{n} | {a['total']:.0f} {a['win']:.0f} {a['fol']:.0f} | {a['iv_all']:.1f} {a['iv_fol']:.1f} | {100*a['iv_fol']/a['fol']:.1f} {100*a['iv_win']/a['win']:.1f} {a['giveup']} || "
          f"{b['total']:.0f} {b['win']:.0f} {b['fol']:.0f} | {b['iv_all']:.1f} {b['iv_fol']:.1f} | {100*b['iv_fol']/b['fol']:.1f} {100*b['iv_win']/b['win']:.1f} {b['giveup']}")
print('SUM t4d / t5d:', {k: (round(v[0], 1), round(v[1], 1)) for k, v in S.items()})
print('pooled iv/fol %%: t4d %.1f t5d %.1f; iv/window %%: %.1f %.1f; iv/total %%: %.1f %.1f' % (100*S['iv_fol'][0]/S['fol'][0], 100*S['iv_fol'][1]/S['fol'][1], 100*S['iv_win'][0]/S['win'][0], 100*S['iv_win'][1]/S['win'][1], 100*S['iv_all'][0]/S['total'][0], 100*S['iv_all'][1]/S['total'][1]))
pf = [(100*b['iv_fol']/b['fol'] - 100*a['iv_fol']/a['fol']) for n, a, b in rows]
pw = [(100*b['iv_win']/b['win'] - 100*a['iv_win']/a['win']) for n, a, b in rows]
pa = [b['iv_all'] - a['iv_all'] for n, a, b in rows]
print('paired diff iv/fol pts: mean %.1f, better %d/12' % (np.mean(pf), sum(x > 0 for x in pf)))
print('paired diff iv/win pts: mean %.1f, better %d/12' % (np.mean(pw), sum(x > 0 for x in pw)))
print('paired diff iv seconds whole run: mean %.1f s, better %d/12' % (np.mean(pa), sum(x > 0 for x in pa)))
