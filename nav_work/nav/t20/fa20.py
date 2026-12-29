"""t20/fa20.py ARM: offers (f20 log) joined with the lock outcome (rows + v19 frames): lock born? correct (on-target share of
its first 15 tracked frames >= 0.5)? Prints feature distributions for correct / wrong births, split by turn (rot > 5)."""
import sys, json, numpy as np, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; A = sys.argv[1]
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
out = []
for t in RECS:
    Z = np.load(f'{N}/t20/sc/frames_{t}_rp_{A}_v19.npz'); K = [json.loads(l) for l in open(f'{N}/t20/out/{t}.trk_rp_{A}.jsonl')]
    for l in open(f'{N}/t20/out/{t}.f20_rp_{A}.jsonl'):
        f = json.loads(l); i = f['i']; k = K[i]
        born = k['st'] == 'track' and (i == 0 or K[i - 1]['id'] != k['id'] or K[i - 1]['st'] != 'track' or K[i - 1]['path'] != k['path'])
        f['born'] = born; f['tag'] = t
        if born:
            idx = [j for j in range(i, min(len(K), i + 60)) if K[j]['id'] == k['id'] and K[j]['st'] == 'track'][:15]
            on = Z['on'][idx]; vis = Z['vis'][idx]
            f['corr'] = float(on.mean()); f['vis'] = float(vis.mean()); f['len'] = sum(1 for q in K[i:] if q['id'] == k['id'])
        out.append(f)
json.dump(out, open(f'{N}/t20/res/offers_{A}.json', 'w'))
B = [f for f in out if f['born'] and f['e'] is not None]
def show(sel, name):
    if not sel: return
    a = lambda key: np.array([key(f) for f in sel], float)
    e = a(lambda f: f['e']); g75 = a(lambda f: f['g'][1]); g90 = a(lambda f: f['g'][2]); oth = a(lambda f: f['oth'][0] if f['oth'] else 0)
    nb = a(lambda f: f['nb']); w = a(lambda f: f['w']); ln = a(lambda f: f['len'])
    print(f"  {name:22s} n={len(sel):4d} e {np.median(e):5.1f} g75 {np.median(g75):4.2f} g90 {np.median(g90):4.2f} e/g90 {np.median(e/np.maximum(g90,0.1)):5.1f} oth1 {np.median(oth):4.1f} nb {np.median(nb):3.0f} w {np.median(w):4.2f} len {np.median(ln):4.0f}")
for kind in ('chain', 'mem'):
    for turn in (False, True):
        S = [f for f in B if f['k'] == kind and (f['rot'] > 5) == turn]
        print(kind, 'turn' if turn else 'slow', 'births', len(S))
        show([f for f in S if f['corr'] >= 0.5], 'correct'); show([f for f in S if f['corr'] < 0.5 and f['vis'] >= 0.5], 'wrong, target vis'); show([f for f in S if f['corr'] < 0.5 and f['vis'] < 0.5], 'wrong, target not vis')
        if kind == 'mem':
            for lab, ss in (('correct', [f for f in S if f['corr'] >= 0.5]), ('wrong', [f for f in S if f['corr'] < 0.5])):
                sc = [f['me'][1] for f in ss if f['me'] and f['me'][1] is not None]; print('     app score', lab, np.round(np.percentile(sc, [10, 50, 90]), 2) if sc else None, len(sc))
        else:
            for lab, ss in (('correct', [f for f in S if f['corr'] >= 0.5]), ('wrong', [f for f in S if f['corr'] < 0.5])):
                sc = [f['me'][1] for f in ss if f['me'] and f['me'][1] is not None]; dd = [f['me'][2] for f in ss if f['me'] and f['me'][2] is not None]
                print(f'     with memory {sum(1 for f in ss if f["me"])}/{len(ss)}; app vs mem p10/50/90', np.round(np.percentile(sc, [10, 50, 90]), 2) if sc else None, 'dist p50', np.round(np.median(dd)) if dd else None)
