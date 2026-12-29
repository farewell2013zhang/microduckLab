"""t20/ana20.py BASE ARM: where ARM loses / gains on-target frames vs BASE (12 tuning recs, TRUTH=v19).
Per lost frame: ARM state (none / wrong / hold), BASE lock birth kind (net/chain/mem) and whether BASE's lock was born during a turn
(cam rot > 5 deg/frame in last 2 frames), and whether ARM had a correct lock in the previous 30 frames that ended (drop reason)."""
import sys, json, numpy as np, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
B, A = sys.argv[1], sys.argv[2]
def fz(t, a):
    for d in (f'{N}/t20/sc', f'{N}/t19/truth'):
        try: return np.load(f'{d}/frames_{t}_rp_{a}_v19.npz')
        except FileNotFoundError: pass
def rows(t, a):
    for d in (f'{N}/t20/out', f'{N}/t19/out'):
        try: return [json.loads(l) for l in open(f'{d}/{t}.trk_rp_{a}.jsonl')]
        except FileNotFoundError: pass
def rot(t):
    z = np.load(f'{N}/t19/res/rs_{t}.npz'); R = z['Rr_cv']; r = np.zeros(len(R))
    for i in range(1, len(R)):
        rel = R[i].T @ R[i - 1]; r[i] = np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1)))
    return np.maximum(r, np.r_[0, r[:-1]])
def births(K):
    b = {}; 
    for k in K:
        if k['st'] == 'track' and k['id'] not in b:
            tr = k['tr'] or []; kind = [x for x in tr if x in ('chain', 'mem')]
            b[k['id']] = (k['i'], (kind[0] if kind else 'net'), k['path'])
    return b
C = collections.Counter(); G = collections.Counter(); tot_turn = 0; tot = 0
for t in RECS:
    zb, za = fz(t, B), fz(t, A); KB, KA = rows(t, B), rows(t, A); r = rot(t); n = min(len(zb['on']), len(za['on']), len(KB), len(KA), len(r))
    tot += n; tot_turn += int((r[:n] > 5).sum())
    bb = births(KB); ba = births(KA)
    onb = zb['trk'][:n] & zb['on'][:n]; ona = za['trk'][:n] & za['on'][:n]
    for i in np.nonzero(onb & ~ona)[0]:
        kb = KB[i]; bi, kind, _ = bb[kb['id']]; bturn = r[bi] > 5
        ka = KA[i]; sa = 'none' if ka['st'] != 'track' else ('hold' if ka['tr'] and ka['tr'][-1] == 'hold' else 'wrong')
        # did ARM have an on-target frame in the 30 before, and how did that lock end
        j0 = max(0, i - 30); had = ona[j0:i].any(); why = ''
        if had:
            last = j0 + int(np.nonzero(ona[j0:i])[0][-1])
            for q in range(last, i + 1):
                if KA[q]['dr']: why = ','.join(KA[q]['dr']); break
        C[(sa, kind, 'bturn' if bturn else 'bslow', 'Ahad:' + (why or '-') if had else 'Anone')] += 1
    for i in np.nonzero(~onb & ona)[0]:
        ka = KA[i]; bi, kind, _ = ba[ka['id']]
        G[(kind, 'turn' if r[bi] > 5 else 'slow')] += 1
print(f'{A} vs {B}: frames {tot}, cam turn>5 deg (2-frame max) share {100*tot_turn/tot:.1f}%')
print('LOST on-target frames (ARM state, BASE birth kind, BASE birth turn, ARM had correct lock in last 30 / drop reason): n')
for k, v in C.most_common(30): print('  ', k, v)
print('GAINED on-target frames by ARM lock birth kind/turn:', dict(G))
