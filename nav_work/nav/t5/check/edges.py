"""per-node error (after fit) and per-edge error (z vs truth relative pose) for a run; node creation time via d_odom match"""
import json, sys, numpy as np
w = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
def rel(a, b):
    c, s = np.cos(a[2]), np.sin(a[2]); dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, w(b[2] - a[2])])
def run(fn, verbose=True):
    S = json.load(open(fn + '.slam.json'))
    N = S['nodes']
    P = np.array([n['pose'][:2] for n in N]); Q = np.array([n['truth'][:2] for n in N])
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); Rm = (U @ Vt).T
    if np.linalg.det(Rm) < 0: Vt[-1] *= -1; Rm = (U @ Vt).T
    t = qc - Rm @ pc; ef = np.hypot(*((P @ Rm.T + t) - Q).T)
    # node time: frame whose d_odom matches node odom
    T = []; D = []
    for l in open(fn):
        if not l.startswith('{"d_odom'): continue
        r = json.loads(l); T.append(r['t']); D.append(r['d_odom'])
    D = np.array(D); T = np.array(T)
    nt = [T[np.argmin(np.hypot(*(D[:, :2] - n['odom'][:2]).T) + np.abs(w(D[:, 2] - n['odom'][2])))] for n in N]
    bad = []
    for e in S['edges']:
        a, b = N[e['a']], N[e['b']]
        tr = rel(a['truth'], b['truth']); z = np.array(e['z'])
        err = np.hypot(*(tr[:2] - z[:2])); eth = np.degrees(abs(w(tr[2] - z[2])))
        bad.append((e['a'], e['b'], e['loop'], err, eth))
    if verbose:
        print(fn.split('/')[-1], 'nodes', len(N), 'mean %.1f max %.1f cm' % (ef.mean() * 100, ef.max() * 100), 'scale', S.get('scale'), 'drift', S.get('drift'))
        print('  node errs cm:', ' '.join(f'{k}:{e*100:.0f}@{nt[k]:.0f}' for k, e in enumerate(ef)))
        for a, b, lp, err, eth in bad:
            if err > 0.08 or eth > 3: print(f'  edge {a}->{b} loop={lp} err {err*100:.1f} cm {eth:.1f} deg  (t {nt[a]:.0f}->{nt[b]:.0f})')
    return ef, bad, nt, S
if __name__ == '__main__':
    for f in sys.argv[1:]: run(f)
