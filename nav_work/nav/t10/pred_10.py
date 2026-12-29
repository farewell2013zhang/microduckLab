"""t10/pred_10.py ARMS SEEDS: design 055 T10 - why 'prediction correct %' (score_h9live pred_correct_share) fell under F1.
pred_correct = tracked & target hidden (not vis, not cannot-tell) & tracker-ray azimuth error <= 10 deg, over tracked & hidden.
Splits tracked-hidden frames by the current lock id: 'carried' = this lock id was on the visible target earlier (a real
prediction of the target), 'never' = lock id never on target before (a background lock held while the target is out of view).
Pooled frames per arm, per run, and prediction-correct inside each class."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; R = f'{N}/t9/runs'
ARMS = sys.argv[1].split(','); SEEDS = [int(x) for x in sys.argv[2].split(',')]
out = {}
for arm in ARMS:
    P = dict(trk=0, hid=0, hok=0, car=0, car_ok=0, nev=0, nev_ok=0, tv=0, gap_car=[], car_ok_coast=0, car_coast=0)
    for s in SEEDS:
        tag = f'{arm}_l_s{s}'
        try:
            Z = np.load(f'{N}/t9/frames_{tag}_live_v.npz'); T = np.load(f'{R}/{tag}.truth.npz')
        except FileNotFoundError: continue
        trk, vis, on, herr, coast = Z['trk'], Z['vis'], Z['on'], Z['herr'], Z['coast']; n = len(trk)
        unk = (T['inview'][:n] > 0) & (T['amb'][:n] > 0)
        K = [json.loads(l) for l in open(f'{R}/{tag}.trk_live.jsonl')][:n]
        lid = np.array([k.get('id', 0) for k in K])
        hid = trk & ~vis & ~unk; hok = hid & (herr <= 10)
        seen = set(); car = np.zeros(n, bool); last_on = {}; gap = np.full(n, np.nan)
        for i in range(n):
            if trk[i] and vis[i] and on[i]: seen.add(lid[i]); last_on[lid[i]] = i
            if hid[i] and lid[i] in seen: car[i] = True; gap[i] = i - last_on[lid[i]]
        r = dict(trk=int(trk.sum()), hid=int(hid.sum()), hok=int(hok.sum()), car=int(car.sum()), car_ok=int((car & hok).sum()),
                 nev=int((hid & ~car).sum()), nev_ok=int((hid & ~car & hok).sum()), tv=int((trk & vis).sum()),
                 car_coast=int((car & coast).sum()), car_ok_coast=int((car & hok & coast).sum()))
        r['pred'] = 100 * r['hok'] / max(r['hid'], 1); r['car_pct'] = 100 * r['car_ok'] / max(r['car'], 1)
        out[tag] = r
        for k in r:
            if k in P: P[k] += r[k]
        P['gap_car'] += list(gap[car])
        print(f"{tag}: trk {r['trk']} tv {r['tv']} hid {r['hid']} pred {r['pred']:.1f}% | carried {r['car']} ok {r['car_ok']} ({r['car_pct']:.1f}%) coast {r['car_coast']} | never-on {r['nev']} ok {r['nev_ok']}")
    g = np.array(P['gap_car'])
    print(f"== {arm} pooled: hid {P['hid']} pred {100*P['hok']/max(P['hid'],1):.1f}% | carried {P['car']} ({100*P['car']/max(P['hid'],1):.0f}% of hid) "
          f"correct {100*P['car_ok']/max(P['car'],1):.1f}% | never-on {P['nev']} correct {100*P['nev_ok']/max(P['nev'],1):.1f}% | "
          f"carried frames per tracked-visible frame {P['car']/max(P['tv'],1):.2f} | carried gap since last on p50/p90 {np.percentile(g,[50,90]) if len(g) else '-'} frames")
json.dump(out, open(f'{N}/t10/pred_10.json', 'w'), indent=1)
