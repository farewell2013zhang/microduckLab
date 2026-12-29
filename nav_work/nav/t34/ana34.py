"""t34/ana34.py ARM [SIMARM]: static-memory statistics of one arm.
twin: (a) T33 long false-blob chains (>= 23 net frames, t33/res/chains_Be7f_twin.json): marked or not, time from chain start to the first
      static blob on it, share of chain frames with a static blob on it; (b) false marks on the real target (static blob centre inside the
      v19 truth box + 10 px while the target is in view): frames, tracks, target still / moving then; (c) smsum counters summed.
sim (SIMARM, E and S, 5 domains + long): false marks on movers (static blob centre within 8 px of mover pixels), counters;
long: late-start latency (target start -> first on-target lock, s; base c3m3 vs arm), slow-scene kept3 / AW, pause-end relock.
Writes res/ana_ARM.json, prints a summary."""
import sys, os, json, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; T34 = f'{N}/t34'
sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, T34); sys.path.insert(0, f'{N}/t18')
import sim31, sim34, m17  # noqa
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]


def smlog(path):
    if not os.path.exists(path): return {}
    return {r['i']: r['s'] for r in map(json.loads, open(path))}


def twin(arm):
    C = json.load(open(f'{N}/t33/res/chains_Be7f_twin.json'))['chains']
    out = dict(chains=[], fm_frames=0, fm_tracks=0, fm_moving=0, fm_still3=0, n={})
    for t in RECS:
        S = smlog(f'{T34}/out/{t}.sm_rp_{arm}.jsonl')
        sm = json.load(open(f'{T34}/out/{t}.smsum_rp_{arm}.json'))
        for k, v in sm['n'].items(): out['n'][k] = out['n'].get(k, 0) + v
        for c in C:
            if c['src'] != t or c['n'] < 23: continue
            bb = c['bb_mid']; cs = [(c['u'], c['v']), (bb[0] + bb[2] / 2, bb[1] + bb[3] / 2)]
            hit = [i for i in range(c['i0'], c['i1'] + 1) if i in S and any(min(np.hypot(s[0] - x, s[1] - y) for x, y in cs) <= 40 for s in S[i])]
            out['chains'].append(dict(src=t, n=c['n'], i0=c['i0'], marked=bool(hit), t_mark=(hit[0] - c['i0']) / 15 if hit else None,
                                      cover=len(hit) / c['n']))
        Z = np.load(f'{N}/t19/truth/{t}.truth19.npz'); tid = set()
        for i, ss in S.items():
            if i >= len(Z['x0']) or not Z['inview'][i] or not (Z['npx'][i] > 0) or not np.isfinite(Z['x0'][i]): continue
            for s in ss:
                if Z['x0'][i] - 10 <= s[0] <= Z['x1'][i] + 10 and Z['y0'][i] - 10 <= s[1] <= Z['y1'][i] + 10:
                    out['fm_frames'] += 1; tid.add((t, s[3])); out['fm_moving'] += int(Z['speed'][i] > 0.1); out['fm_still3'] += int(Z['still_s'][i] >= 3)
                    out.setdefault('fm_list', []).append([t, i, s[3]]); break
        out['fm_tracks'] += len(tid)
    L = [c for c in out['chains']]; m = [c for c in L if c['marked']]
    out['sum'] = dict(n_chains=len(L), marked=len(m), frames=int(sum(c['n'] for c in L)), frames_marked_chains=int(sum(c['n'] for c in m)),
                      cover_w=float(sum(c['cover'] * c['n'] for c in L) / max(1, sum(c['n'] for c in L))),
                      t_mark_med=float(np.median([c['t_mark'] for c in m])) if m else None)
    return out


def sim(arm, st):
    out = dict(fm_frames=0, fm_tracks=0, n={}, by_dom={})
    for dom in ['simrec', 'simreal', 'photo', 'style', 't13c', 'long']:
        fd = 0
        for q in sim31.seqs(dom):
            tag = q.replace('/', '__') + '_' + st
            p = f'{T34}/out/{tag}.sm_{arm}.jsonl'
            if not os.path.exists(f'{T34}/out/{tag}.smsum_{arm}.json'): continue
            sm = json.load(open(f'{T34}/out/{tag}.smsum_{arm}.json'))
            for k, v in sm['n'].items(): out['n'][k] = out['n'].get(k, 0) + v
            S = smlog(p)
            if not S: continue
            Z = sim31.truth(q); tid = set()
            for i, ss in S.items():
                mv = Z['mv'][i]
                if not mv.any(): continue
                for s in ss:
                    u, v = int(np.clip(s[0], 0, mv.shape[1] - 1)), int(np.clip(s[1], 0, mv.shape[0] - 1))
                    if mv[max(0, v - 8):v + 9, max(0, u - 8):u + 9].any():
                        fd += 1; tid.add(s[3]); out.setdefault('fm_list', []).append([q, st, i, s[3]]); break
            out['fm_tracks'] += len(tid)
        out['by_dom'][dom] = fd; out['fm_frames'] += fd
    return out


def long_risk(arm, base='c3m3'):
    R = {}
    for st in ('E', 'S'):
        late, slow = [], []
        for q in sim31.seqs('long'):
            tag = q.replace('/', '__') + '_' + st
            fa, fb = f'{T34}/sc/{tag}_{arm}.npz', f'{T34}/sc/{tag}_{base}.npz'
            if not (os.path.exists(fa) and os.path.exists(fb)): continue
            info = sim34.long_info(q); fps = sim31.fps_of(q); A, B = np.load(fa), np.load(fb)
            if info['late'] > 0:
                s0 = int(round(info['late'] * fps)); r = []
                for Z in (B, A):
                    ok = np.nonzero(Z['trk'][s0:] & Z['on'][s0:])[0]; r.append(float(ok[0] / fps) if len(ok) else None)
                late.append([q.split('/')[-1], round(info['late'], 1)] + r)
            if info['slope'] < 1:
                g = lambda Z: (100 * Z['on'][Z['vis']].mean() if Z['vis'].any() else None, 100 * (Z['trk'] & ~Z['on']).sum() / max(1, Z['trk'].sum()))
                slow.append([q.split('/')[-1], g(B), g(A)])
        R[st] = dict(late=late, slow=slow)
    return R


if __name__ == '__main__':
    arm = sys.argv[1]; J = {'twin': twin(arm)}
    print('twin chains', J['twin']['sum'], '| false marks on target: frames', J['twin']['fm_frames'], 'tracks', J['twin']['fm_tracks'],
          'moving', J['twin']['fm_moving'], 'still>=3s', J['twin']['fm_still3'])
    print('twin counters', J['twin']['n'])
    if len(sys.argv) > 2:
        sa = sys.argv[2]
        for st in ('E', 'S'):
            J[f'sim_{st}'] = sim(sa, st); s = J[f'sim_{st}']
            print(f'sim {st} false marks on movers: frames', s['fm_frames'], 'tracks', s['fm_tracks'], s['by_dom'], '| marked', s['n'].get('marked'), 'cleared', s['n'].get('cleared'))
        J['long'] = long_risk(sa)
        for st in ('E', 'S'):
            L = J['long'][st]
            print(f'long {st} late start [seq, start s, base latency s, arm latency s]:', L['late'])
            print(f'long {st} slow scenes [seq, (kept, AW) base, arm]:', [[a, tuple(round(x, 1) if x is not None else None for x in b), tuple(round(x, 1) if x is not None else None for x in c)] for a, b, c in L['slow']])
    json.dump(J, open(f'{T34}/res/ana_{arm}.json', 'w'), default=float)
