"""t28/ana28.py SUF: extra step-1 cues for chain-force births (res/ch28_SUF.json): (a) frame noise unit from the net cache scs (percentiles over
pixels outside the raw net mask) at each chain hit and the blob epi relative to it; (b) target continuity: net frames since the last trusted
lock ended and |bearing| between that lock (at its end) and the chain blob (truth camera yaw + pinhole; diagnostic of an online cue)."""
import sys, json, math, glob, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28'); from ch28 import auc
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; suf = sys.argv[1]
O = json.load(open(f'{N}/t28/res/ch28_{suf}.json')); CD = f'{N}/t19/cache_real'
FX, CX = 434.6, 319.5; SG = float(sys.argv[2]) if len(sys.argv) > 2 else -1.0
by = {}
for o in O: by.setdefault(o['tag'], []).append(o)
def cache(tag):
    D = {}
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])): D[int(z[f'i_{j}'])] = (f, j)
    return D
for tag, L in by.items():
    D = cache(tag); rows = [json.loads(l) for l in open(f'{N}/t28/out/{tag}.trk_rp_{suf}.jsonl')]
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); yaw = Z['cyaw']
    H = {}
    for l in open(f'{N}/t28/out/{tag}.ch_rp_{suf}.jsonl'):
        c = json.loads(l); H[c['i']] = c
    zc = {}
    for o in L:
        c = H[o['i']]; rr = []
        for x in c['h']:
            i = x['i']
            if i not in D or 'e' not in x: continue
            f, j = D[i]
            if f not in zc: zc = {f: np.load(f)}
            z = zc[f]; sh = tuple(z[f'shape_{j}']); m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh)[::4, ::4] > 0
            s = z[f'scs_{j}'].astype(np.float32); out = s[~m]; pos = out[out > 0.1]
            q90 = float(np.percentile(pos, 90)) if pos.size > 20 else 0.0; q99 = float(np.percentile(out, 99))
            rr.append((x['e'], q90, q99, float((out >= 4).mean())))
        if rr:
            a = np.array(rr); o['f']['nu90'] = float(a[:, 1].mean()); o['f']['nu99'] = float(a[:, 2].mean()); o['f']['still_strong'] = float(a[:, 3].mean())
            o['f']['e_nu90'] = float(np.mean(a[:, 0] / (a[:, 1] + 1))); o['f']['e_nu99'] = float(np.mean(a[:, 0] / (a[:, 2] + 1)))
            o['f']['ns_nu'] = int(sum(a[:, 0] >= np.maximum(4, a[:, 2])))
        # target continuity: last trusted track row before i (not hold)
        i = o['i']; k = i - 1
        while k >= 0 and not (rows[k]['st'] == 'track' and isinstance(rows[k]['tr'], list) and len(rows[k]['tr']) >= 3 and rows[k]['tr'][2] == 1 and rows[k]['tr'][-1] != 'hold'): k -= 1
        if k >= 0 and rows[k]['u'] is not None:
            o['f']['since'] = (i - k) / 15.0
            b1 = yaw[k] - SG * math.atan((rows[k]["u"] - CX) / FX); b2 = yaw[i] - SG * math.atan((o["cu"] - CX) / FX)
            d = (b2 - b1 + math.pi) % (2 * math.pi) - math.pi; o['f']['dbear'] = abs(math.degrees(d))
            o['f']['dbear_rate'] = o['f']['dbear'] / max(o['f']['since'], 0.2)
json.dump(O, open(f'{N}/t28/res/ch28_{suf}x.json', 'w'))
R = [o for o in O if o['right']]; W = [o for o in O if not o['right']]
for k in ('nu90', 'nu99', 'still_strong', 'e_nu90', 'e_nu99', 'ns_nu', 'since', 'dbear', 'dbear_rate'):
    r = [o['f'][k] for o in R if k in o['f']]; w = [o['f'][k] for o in W if k in o['f']]
    wr = [o['ON'] for o in R if k in o['f']]; ww = [o['W'] for o in W if k in o['f']]
    print(f'{k:12s} {len(r):4d} {len(w):4d} {np.median(r):8.3f} {np.median(w):8.3f} {auc(r, w):6.2f} {auc(r, w, wr, ww):6.2f}')
