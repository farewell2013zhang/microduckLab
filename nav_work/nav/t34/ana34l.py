"""t34/ana34l.py TAG [--draw] | --sum SEEDS: T34 online analysis.
Per run (TAG = t34b_l_sS or t34v_l_sS; needs post34 outputs): behaviour proxies from runs/TAG.trk_live.jsonl (recorded-frame order, conv_17)
+ truth v19 (truth/frames_TAG_live_v19.npz, truth/TAG.truth19.npz): tracking %, first lock (s from the first frame), first on-target lock,
relock times (track lost -> next track, s). For tv5 runs (row field smv = static blobs vetoed on that net frame) also the static-memory
stats: SM counters (runs/TAG.smsum.json), false marks on the real target (static blob centre inside the v19 truth box + 10 px while the
target is in view; same definition as offline ana34): frames, tracks, moving (speed > 0.1) / still >= 3 s; longest false-mark event.
--draw: the longest false-mark event of the run (>= 3 net frames) -> draw/tv5on_falsestatic_TAG_fI_nN.jpg (original | result: green truth,
yellow static boxes, red lock). Writes res/anal34_TAG.json. --sum SEEDS: pooled table over the seeds (both arms) -> stdout."""
import sys, os, json, numpy as np, cv2
O = os.environ.get('ANA_O', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); RD = f'{O}/runs'
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')


def one(tag, draw=False):
    K = [json.loads(l) for l in open(f'{RD}/{tag}.trk_live.jsonl')]
    Q = np.load(f'{O}/truth/frames_{tag}_live_v19.npz'); Z = np.load(f'{O}/truth/{tag}.truth19.npz')
    n = min(len(K), len(Q['vis'])); t = np.array([K[i]['sim_t'] for i in range(n)]); trk = Q['trk'][:n]; on = Q['on'][:n]
    r = dict(tag=tag, n=n, trk_pct=float(100 * trk.mean()))
    fi = np.nonzero(trk)[0]; r['first_lock'] = float(t[fi[0]] - t[0]) if len(fi) else None
    fo = np.nonzero(trk & on)[0]; r['first_on'] = float(t[fo[0]] - t[0]) if len(fo) else None
    rl = []; lost = None
    for i in range(1, n):
        if trk[i - 1] and not trk[i]: lost = t[i]
        if trk[i] and not trk[i - 1] and lost is not None: rl.append(float(t[i] - lost)); lost = None
    r['relock'] = rl
    if os.path.exists(f'{RD}/{tag}.smsum.json'):
        sm = json.load(open(f'{RD}/{tag}.smsum.json')); r['sm_n'] = sm['n']; r['nosimt'] = sm.get('nosimt'); r['marks'] = sum(1 for e in sm['ev'] if e[0] == 'mark')
        fm = np.zeros(n, bool); tid = set(); mov = st3 = 0; nvf = 0; sm_ms = []
        for i in range(n):
            k = K[i]
            if k.get('skip') or not k.get('smv'): continue
            nvf += 1
            if not Z['inview'][i] or not (Z['npx'][i] > 0) or not np.isfinite(Z['x0'][i]): continue
            for s in k['smv']:
                if Z['x0'][i] - 10 <= s[0] <= Z['x1'][i] + 10 and Z['y0'][i] - 10 <= s[1] <= Z['y1'][i] + 10:
                    fm[i] = True; tid.add(s[3]); mov += int(Z['speed'][i] > 0.1); st3 += int(Z['still_s'][i] >= 3); break
        L = [json.loads(l) for l in open(f'{RD}/{tag}.live.jsonl')]
        sm_ms = [x['sm_ms'] for x in L if x.get('sm_ms') is not None]
        r.update(veto_frames=nvf, fm_frames=int(fm.sum()), fm_tracks=len(tid), fm_moving=mov, fm_still3=st3,
                 fm_on_lost=int((fm & Q['vis'][:n] & ~on).sum()), sm_ms_mean=float(np.mean(sm_ms)) if sm_ms else None,
                 sm_ms_p95=float(np.percentile(sm_ms, 95)) if sm_ms else None)
        # longest false-mark event (gaps of non-net frames bridged: <= 3 frames)
        idx = np.nonzero(fm)[0]; ev = []
        if len(idx):
            a = b = idx[0]; c = 1
            for i in idx[1:]:
                if i - b <= 3: b = i; c += 1
                else: ev.append((c, a, b)); a = b = i; c = 1
            ev.append((c, a, b))
        r['fm_events'] = sorted(ev, reverse=True)[:5]
        if draw and ev and max(ev)[0] >= 3 and os.path.isdir(f'{RD}/{tag}_frames'):
            c, a, b = max(ev); r['draw'] = drawev(tag, K, Z, a, b, c)
    json.dump(r, open(f'{O}/res/anal34_{tag}.json', 'w'), default=int)
    return r


def drawev(tag, K, Zn, a, b, c):
    from load import load
    from truth_8 import truth_v
    Z = np.load(f'{RD}/{tag}.truth.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, RD)['F']; pan = []
    for j in (max(0, a - 6), a, (a + b) // 2, b):
        bgr = cv2.imread(F['path'][j]); res = bgr.copy()
        try:
            tm = truth_v(bgr, Z, j)[0]; res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
        except Exception: pass
        x0, y0, x1, y1 = Zn['x0'][j], Zn['y0'][j], Zn['x1'][j], Zn['y1'][j]
        if np.isfinite(x0): cv2.rectangle(res, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 1)
        k = K[j]; lab = f'f{j}'
        for s in (k.get('smv') or []): cv2.rectangle(res, (int(s[5]), int(s[6])), (int(s[7]), int(s[8])), (0, 255, 255), 2)
        if k.get('bb') and k['st'] == 'track': cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), (0, 0, 255), 2)
        if k.get('u') is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, (0, 0, 255), -1)
        lab += f" {k['st']} sp{Zn['speed'][j]:.2f} still{Zn['still_s'][j]:.1f}"
        cv2.putText(res, lab, (4, 20), 0, 0.5, (255, 255, 255), 1); pan.append(np.hstack([bgr, res]))
    im = cv2.resize(np.vstack([np.hstack(pan[:2]), np.hstack(pan[2:])]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    p = f'{O}/draw/tv5on_falsestatic_{tag}_f{a}_n{c}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print('draw', p, flush=True)
    return p


def summ(S):
    for arm in ('t34b', 't34v'):
        R = [json.load(open(f'{O}/res/anal34_{arm}_l_s{s}.json')) for s in S if os.path.exists(f'{O}/res/anal34_{arm}_l_s{s}.json')]
        if not R: continue
        fl = [r['first_lock'] for r in R if r['first_lock'] is not None]; fo = [r['first_on'] for r in R if r['first_on'] is not None]
        rl = sum([r['relock'] for r in R], [])
        print(f"{arm}: runs {len(R)} tracking {np.mean([r['trk_pct'] for r in R]):.1f}% | first lock med {np.median(fl):.1f} p90 {np.percentile(fl, 90):.1f} s | "
              f"first on-target med {np.median(fo):.1f} p90 {np.percentile(fo, 90):.1f} s (none in {len(R) - len(fo)}) | relock n {len(rl)} med {np.median(rl):.2f} p90 {np.percentile(rl, 90):.2f} s")
        if arm == 't34v':
            n = {}
            for r in R:
                for k, v in r.get('sm_n', {}).items(): n[k] = n.get(k, 0) + v
            print(f"  static memory: marks {sum(r.get('marks', 0) for r in R)} veto frames {sum(r.get('veto_frames', 0) for r in R)} | false marks on target: "
                  f"frames {sum(r.get('fm_frames', 0) for r in R)} tracks {sum(r.get('fm_tracks', 0) for r in R)} (moving {sum(r.get('fm_moving', 0) for r in R)}, "
                  f"still>=3s {sum(r.get('fm_still3', 0) for r in R)}, visible+not on {sum(r.get('fm_on_lost', 0) for r in R)}) | nosimt {sum(r.get('nosimt') or 0 for r in R)}")
            print(f"  counters {n}")
            ms = [r['sm_ms_mean'] for r in R if r.get('sm_ms_mean') is not None]; p95 = [r['sm_ms_p95'] for r in R if r.get('sm_ms_p95') is not None]
            if ms: print(f"  sm_ms per net frame (live, P cores): mean {np.mean(ms):.2f} p95(med over runs) {np.median(p95):.2f}")
            for r in R:
                if r.get('fm_events'): print(f"  {r['tag']}: fm frames {r['fm_frames']} longest events {r['fm_events'][:3]} draw {r.get('draw')}")


if __name__ == '__main__':
    if sys.argv[1] == '--sum': summ([int(x) for x in sys.argv[2].split(',')])
    else:
        r = one(sys.argv[1], '--draw' in sys.argv)
        print(sys.argv[1], {k: v for k, v in r.items() if k not in ('relock', 'sm_n', 'fm_events')})
