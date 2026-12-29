"""t50/pm51.py NAME f0 f1: print strict / vetoed bodies with T50 metrics from a probe pickle"""
import sys, pickle, numpy as np
P = pickle.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/out/probe_{sys.argv[1]}.pkl', 'rb'))
r = lambda d: None if d is None else (round(d['grel'], 1), round(d['gse'], 1), round(d['z'], 1))
for f in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    for b in P['B'].get(f, []):
        m = b.get('m50')
        if not m: continue
        print(f, b['area'], 'S' if b['strict'] else '-', m['why'], 'rr %.2f' % m['rr'], 'dis %.3f/%.3f' % (m['dis_b'] or -1, m['dis_r'] or -1), 'nin', m['n_in'],
              'b_r', r(m['body_r']), 'b_lr', r(m['body_lr']), 'i_r', r(m['int_r']), 'i_lr', r(m['int_lr']), 'para', None if m['para'] is None else (round(m['para']['z'], 1), round(m['para']['chi2r'], 1), m['para']['ok']), 'dv', np.round(b['dv'], 1), 'traj', b['tests']['traj'])
