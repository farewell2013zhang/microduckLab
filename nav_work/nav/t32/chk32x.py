"""t32/chk32.py TAG NETS [K]: step-1 checks of 039 (e39) on one twin tuning recording.
Samples (from c3m3 = t29 rp_c3c rows + v19 truth; at most NS per kind, >= 100 frames apart, rng 0):
  S1 stopped target visible for the whole window (truth speed <= 0.1 and still_s >= 0.5 at the seed frame); seeds 'truth' (truth mask centroid)
     and 'h2' (c3m3 lock point, if c3m3 tracks at the seed frame)
  S2 c3m3 wrong lock (tracking, not on) through the whole window, inside a wrong segment >= 30 frames; seed 'h2'
  S3 c3m3 on the moving target through the window; seed 'h2'
Seed cut: _start with motion_marks off (039's own cut refuses a seed without motion evidence).
Check = engine started WARM frames before the seed frame (no seed: free), at the seed frame tracker._start(rgb, u, v), then K-1 more frames.
Outcome per check (window end): seg_fail (start refused) | mov (tracking, surface_confirmed or has_moved) | still (tracking without motion,
or dropped 'never_moved' = 039 saw the seeded thing still) | lost (dropped for another reason / lost).  Writes chk/TAG_NET.jsonl + chk/TAG_NET.npz (end masks)."""
import os, sys, time, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t32')
SC = float(os.environ.get('SCALE', '1')); os.environ['VS_SCALE'] = str(SC)
import e39
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7q', 't7', 't8', 't19/truth'): sys.path.insert(0, f'{N}/{p}')
import numpy as np, cv2, common
common.RUNS = f'{N}/t9/runs'
_ld = common.load; common.load = lambda t, runs=common.RUNS: _ld(t, runs)
from truth19 import truth_v19
tag, nets = sys.argv[1], sys.argv[2].split(',')
K_ = int(sys.argv[3]) if len(sys.argv) > 3 else 16; WARM = 4; NS = int(os.environ.get('NS', '6'))
Z = dict(np.load(f'{N}/t19/truth/{tag}.truth19.npz'))
B = dict(np.load(f'{N}/t29/sc/frames_{tag}_rp_c3c_v19.npz'))
rows = [json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')]
n = len(rows); trk, on, vis = B['trk'][:n], B['on'][:n], B['vis'][:n]
spd = Z['speed'][:n]; still_s = Z['still_s'][:n]; t = Z['sim_t'][:n]
gap = np.r_[True, np.diff(t) > 0.2]
rng = np.random.default_rng(0); SFX = ('' if SC == 1 else f'_h{int(SC * 100)}') + os.environ.get('E39_SFX', os.environ.get('TSFX', ''))


def win_ok(s):   # seed frame s, window s..s+K_-1, warm s-WARM..: no recorder gap
    a, b = s - WARM, s + K_
    return a >= 1 and b <= n and not gap[a + 1:b].any()


def pick(cand):
    cand = [s for s in cand if win_ok(s)]; rng.shuffle(cand); out = []
    for s in cand:
        if all(abs(s - o) >= 100 for o in out): out.append(int(s))
        if len(out) >= NS: break
    return sorted(out)


def allw(m, s): return bool(m[s:s + K_].all())
wrong = trk & ~on
seglen = np.zeros(n, int); j = 0
while j < n:
    if wrong[j]:
        k = j
        while k < n and wrong[k]: k += 1
        seglen[j:k] = k - j; j = k
    else: j += 1
S1 = pick([s for s in range(n - K_) if allw(vis, s) and allw(spd <= 0.1, s) and still_s[s] >= 0.5])
S2 = pick([s for s in range(n - K_) if allw(wrong, s) and seglen[s] >= 30])
S3 = pick([s for s in range(n - K_) if allw(on, s) and allw(spd > 0.1, s)])
jobs = [(s, 'S1', 'truth') for s in S1] + [(s, 'S1', 'h2') for s in S1 if trk[s]] + [(s, 'S2', 'h2') for s in S2] + [(s, 'S3', 'h2') for s in S3]
print(tag, 'S1', S1, 'S2', S2, 'S3', S3, flush=True)
tmask = lambda bgr, i: truth_v19(bgr, Z, i)[0] if Z['inview'][i] > 0 else np.zeros(bgr.shape[:2], bool)
for net in nets:
    BC = e39.be7f_cache(tag) if net == 'be7f' else None
    res = []; masks = {}
    for (s, kind, seed) in jobs:
        E = e39.E39(np.diag([SC, SC, 1.0]) @ common.K, net=net); tr = E.tr
        info = {'tag': tag, 'net': net, 'kind': kind, 'seed': seed, 's': s, 'k': K_, 'states': '', 'ms': []}
        last_m = None; last_drop = None; seg_ok = None; mov = False; endi = None
        for fr in common.frames(tag, s - WARM, s + K_):
            i = fr['i']; rgb = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB)
            if SC != 1: rgb = cv2.resize(rgb, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
            if BC is not None:
                pi = max([q for q in (i, i - 1) if q in BC], default=None)
                if pi is not None: E.ext = e39.be7f_maps(BC[pi], rgb.shape[:2])
            t0 = time.perf_counter()
            if i == s:   # seed: one normal step (keeps flow / layer / history consistent), then replace the lock by the seed
                E.step(rgb, fr['rel'], fr['stp'], fr['normal'], fr['height'])
                if seed == 'truth':
                    tm = tmask(fr['bgr'], i); ys, xs = np.nonzero(tm); su, sv = float(xs.mean()) * SC, float(ys.mean()) * SC
                else:
                    su, sv = float(rows[i]['u']) * SC, float(rows[i]['v']) * SC
                tr.template = None
                mmk = tr.motion_marks; tr.motion_marks = None   # h2 / truth supplies the evidence: cut by colour from the point (039 itself refuses still seeds)
                ob = tr._start(rgb, su, sv); tr.motion_marks = mmk; seg_ok = ob.state == 'track'; info['seed_uv'] = [round(su), round(sv)]
                if seg_ok: last_m = tr.object_mask.copy()
                st = 'S' if seg_ok else 'F'
            else:
                ob = E.step(rgb, fr['rel'], fr['stp'], fr['normal'], fr['height'])
                if i < s: info['ms'].append(round((time.perf_counter() - t0) * 1000)); continue
                st = 'T' if tr.tracking else 'A'
                if seg_ok and tr.tracking and tr.object_mask is not None: last_m = tr.object_mask.copy()
                if seg_ok and tr.tracking and (tr.surface_confirmed or tr._has_moved()): mov = True
                if seg_ok and not tr.tracking and last_drop is None and 'T' in info['states'] + 'S': last_drop = getattr(tr, 'last_drop', None)
            info['ms'].append(round((time.perf_counter() - t0) * 1000)); info['states'] += st; endi = i
        # outcome
        if not seg_ok: oc = 'seg_fail'
        elif info['states'][-1] == 'T' and mov: oc = 'mov'
        elif info['states'][-1] == 'T': oc = 'still'
        elif last_drop == 'never_moved': oc = 'still'
        else: oc = 'lost'
        bgr = cv2.imread(common.load(tag)['F']['path'][endi]); tm = tmask(bgr, endi)
        tmd = cv2.dilate(tm.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        if SC != 1 and last_m is not None: last_m = cv2.resize(last_m.astype(np.uint8), (tm.shape[1], tm.shape[0]), interpolation=cv2.INTER_NEAREST)
        ov = None if last_m is None else round(float((last_m.astype(bool) & tmd).sum() / max(1, last_m.astype(bool).sum())), 3)
        info.update(oc=oc, mov=mov, drop=last_drop, end=endi, ov_truth=ov, tpx=int(tm.sum()), h2_trk=bool(trk[endi]), h2_on=bool(on[endi]),
                    h2_uv=[rows[endi]['u'], rows[endi]['v']], prob=round(float(tr.belief.object_probability), 3), area=None if last_m is None else int(last_m.astype(bool).sum()))
        if last_m is not None: masks[f'{kind}_{seed}_{s}'] = np.packbits(last_m.astype(bool)[::2, ::2])
        res.append(info); print(json.dumps({k: info[k] for k in ('kind', 'seed', 's', 'states', 'oc', 'drop', 'ov_truth', 'h2_on')}), 'ms_med', int(np.median(info['ms'])), flush=True)
    with open(f'{N}/t32/chk/{tag}_{net}{SFX}.jsonl', 'w') as f:
        for r in res: f.write(json.dumps(r) + '\n')
    np.savez_compressed(f'{N}/t32/chk/{tag}_{net}{SFX}.npz', **masks)
print('CHK32 DONE', tag, flush=True)
