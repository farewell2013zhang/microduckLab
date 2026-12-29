# per-lock-id wrong-frame table: python segB.py TAG [TOP] [T0 T1]
import sys, json, numpy as np, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t18'
tag = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 15
t0, t1 = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (-1, 1e9)
K = [json.loads(l) for l in open(f'{N}/runs/{tag}.trk_live.jsonl')]
Z = np.load(f'{N}/frames_{tag}_live_v.npz'); trk, on, vis = Z['trk'], Z['on'], Z['vis']
n = min(len(K), len(trk))
S = collections.OrderedDict()
for i in range(n):
    k = K[i]
    if k['sim_t'] < t0 or k['sim_t'] > t1: continue
    if k['st'] not in ('track', 'observe'): continue
    s = S.setdefault(k.get('id'), dict(f0=i, t0=k['sim_t'], n=0, trk=0, aw=0, on=0, vis=0, obs=0, hold=0, dec=0, path=k.get('path'), tr0=k.get('tr'), trs=[], tags=collections.Counter()))
    s['f1'] = i; s['t1'] = k['sim_t']; s['n'] += 1
    s['obs'] += k['st'] == 'observe'; s['trk'] += bool(trk[i]); s['aw'] += bool(trk[i] and not on[i]); s['on'] += bool(trk[i] and on[i]); s['vis'] += bool(vis[i])
    tr = k.get('tr') or []
    if 'hold' in tr: s['hold'] += 1
    if 'dec' in tr: s['dec'] += 1
    for x in tr:
        if isinstance(x, str): s['tags'][x] += 1
    if len(tr) >= 3 and not isinstance(tr[2], str): s['trs'].append(tr[2])
    s['trl'] = tr
aw_tot = int((trk[:n] & ~on[:n]).sum())
print(f"{tag}: AW total {aw_tot}, trk {int(trk[:n].sum())}, observe rows {sum(k['st']=='observe' for k in K)}, lock ids {len(S)}")
L = sorted(S.items(), key=lambda x: -x[1]['aw']); cum = 0
for lid, s in L[:top]:
    cum += s['aw']
    trusted = f"{100*np.mean(s['trs']):.0f}%" if s['trs'] else '-'
    print(f" id{lid} f{s['f0']}-{s['f1']} t{s['t0']:.1f}-{s['t1']:.1f} rows {s['n']} trk {s['trk']} AW {s['aw']} on {s['on']} vis {s['vis']} obs {s['obs']} hold {s['hold']} dec {s['dec']} path {s['path']} tr0 {s['tr0']} trL {s['trl']} trusted {trusted} tags {dict(s['tags'])} cum {100*cum/max(aw_tot,1):.0f}%")
if '--json' in sys.argv:
    json.dump({str(k): {kk: (vv if not isinstance(vv, collections.Counter) else dict(vv)) for kk, vv in v.items() if kk != 'trs'} for k, v in S.items()}, open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/t18why/seg_{tag}.json', 'w'))
