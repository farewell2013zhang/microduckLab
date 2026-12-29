"""t48/devset48.py: tune-only dev frame lists (s217+s218): NEG = every 3rd window without a visible moving target (1.0 s),
FOUND = T47-found segments, MISS = T47-missed segments, CLIP = the 2 user clips. `cache K` builds the raw flow cache (worker K of 2)."""
import sys, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51')
import numpy as np, ref46 as M, core51 as C, eval51 as E
N = M.N; TUNE = ('t42v_l_s217', 't42v_l_s218')


def sets():
    J = json.load(open(f'{N}/t47/res/eval47.json')); out = []
    neg = [r for r in J['res'] if not r['anyvis'] and r['W'] == 1.0 and r['tag'] in TUNE][::3]
    for r in neg:
        T = np.load(f'{N}/diag45/out/{r["tag"]}.pose45.npz')['sim_t']
        i0, i1 = E.windows(r['tag'], T, E.cases_of(r['tag'])[r['ci']], 1.0); out.append(('NEG', r['tag'], i0, i1))
    for s in J['seg']:
        if s['tag'] in TUNE: out.append(('FOUND' if s['detected'] else 'MISS', s['tag'], s['f0'], s['f1']))
    T = np.load(f'{N}/diag45/out/t42v_l_s218.pose45.npz')['sim_t']
    for a, b in ((170.0, 174.0), (450.0, 454.5)):
        fr = [f for f in range(len(T)) if a - 0.01 <= T[f] <= b + 0.01]; out.append(('CLIP', 't42v_l_s218', fr[0], fr[-1]))
    return out


if __name__ == '__main__':
    K = int(sys.argv[2]); clips = {}; n = 0
    for i, (kind, tag, a, b) in enumerate(sets()):
        if i % 2 != K: continue
        clips.setdefault(tag, M.Clip(tag))
        for f in range(a, b + 1): C.raw(clips[tag], f); n += 1
    print('CACHE DONE', K, n, flush=True)
