"""t35/diag35.py [SUF] [--draw N]: why does c3m3 lose stopped / slowing targets (T35 step 1).
Frames: c3m3 twin 12 recs (rows t29/out TAG.trk_rp_SUF.jsonl, scores t28/sc frames_TAG_rp_SUF_v19.npz; SUF default c3c), truth v19.
Classes as stopgap35: A = locked at stop (<=0.2 s), B = lock lost 0.2-1 s before the stop, C = 1-3 s before.
For every run of lost visible still<3s frames (A) / the lock end before the stop (B, C), the lock-end frame j (first frame not ON after an
ON frame) is classified: drop reason (row j 'dr'), hold ended (row j-1 was a SHOLD hold), wrong (slide = same lock id, relock = new id),
plus flags: fast turn (camera > 5 deg/frame (median 2) in j-2..j), out-of-view gap, lock untrusted, image speed > 3 px/frame (VH not started).
Prints frame-weighted table; --draw N: N images per cause (before | end | +5, original | result), t35/draw/diag/."""
import sys, os, json, collections, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7', 'g7', 't19/truth'): sys.path.insert(0, f'{N}/{p}')
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
SUF = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'c3c'
ROWD = os.environ.get('ROWD', f'{N}/t29/out'); SCD = os.environ.get('SCD', f'{N}/t28/sc')
NDRAW = int(sys.argv[sys.argv.index('--draw') + 1]) if '--draw' in sys.argv else 0
ang = lambda A: float(np.degrees(np.arccos(np.clip((np.trace(A) - 1) / 2, -1, 1))))


def classify(rows, j, on, vis, rot):
    a, b = rows[j - 1], rows[j]
    tr_a = a.get('tr') or []
    held = 'hold' in [x for x in tr_a if isinstance(x, str)]
    fl = []
    if max(rot[max(0, j - 2):j + 1]) > 5.0: fl.append('fastturn')
    if b['st'] == 'track':
        bh = 'hold' in [x for x in (b.get('tr') or []) if isinstance(x, str)]
        if held and bh: cause = 'hold_off'   # held point is off the target
        elif bh: cause = 'hold_wrongstart'
        elif b['path'] != a['path'] or held: cause = 'relock_else'
        else: cause = 'slide'
    else:
        d = b.get('dr') or []
        if held: cause = 'hold_end'
        elif d: cause = 'drop_' + d[0]
        else: cause = 'drop_other'
        if not held and a['st'] == 'track' and isinstance(tr_a, list) and len(tr_a) >= 3 and isinstance(tr_a[2], int) and tr_a[2] == 0: fl.append('untrusted')
    return cause, fl


def main():
    T = collections.defaultdict(lambda: [0, 0]); EV = []
    for tag in TAGS:
        f = np.load(f'{SCD}/frames_{tag}_rp_{SUF}_v19.npz'); vis, on = f['vis'].astype(bool), f['on'].astype(bool); n = len(vis)
        rows = [json.loads(l) for l in open(f'{ROWD}/{tag}.trk_rp_{SUF}.jsonl')][:n]
        Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); sp = Z['speed'][:n]; st = sp <= 0.1
        R = np.load(f'{N}/t19/res/rs_{tag}.npz')['Rr_cv']; rot = np.zeros(n)
        for i in range(1, n): rot[i] = ang(R[i].T @ R[i - 1])
        c = 0; cat = None; i0 = 0
        for i in range(n):
            if st[i]:
                if c == 0:
                    prev = np.nonzero(on[:i])[0]; gap = (i - prev[-1]) / 15.0 if len(prev) else 1e9
                    cat = 'A' if gap <= 0.2 else 'B' if gap <= 1 else 'C' if gap <= 3 else None; i0 = i
                    if cat in ('B', 'C'):
                        j = prev[-1] + 1
                        lost = int(sum(1 for k in range(i, min(n, i + 45)) if st[k] and vis[k] and not on[k] and all(st[i:k + 1])))
                        if lost:
                            cause, fl = classify(rows, j, on, vis, rot)
                            if not vis[j:i].all(): fl.append('outofview')
                            vel = rows[j - 1].get('half'); EV.append(dict(tag=tag, cat=cat, j=int(j), stop=int(i), cause=cause, fl=fl, lost=lost, spd=float(sp[j])))
                c += 1
            else: c = 0; cat = None
        # A: runs of lost visible still<3s frames
        c = 0; cat = None
        i = 0
        while i < n:
            if st[i]:
                if c == 0:
                    prev = np.nonzero(on[:i])[0]; gap = (i - prev[-1]) / 15.0 if len(prev) else 1e9; cat = 'A' if gap <= 0.2 else None
                c += 1
                if cat == 'A' and c / 15.0 < 3 and vis[i] and not on[i]:
                    # start of a lost run: lock-end frame = first non-ON frame after the last ON frame
                    prev = np.nonzero(on[:i])[0]; j = prev[-1] + 1
                    k = i; lost = 0
                    while k < n and st[k] and (c + k - i) / 15.0 < 3 and not on[k]:
                        lost += int(vis[k]); k += 1
                    cause, fl = classify(rows, j, on, vis, rot)
                    if not vis[j:i + 1].all(): fl.append('outofview')
                    EV.append(dict(tag=tag, cat='A', j=int(j), stop=int(i), cause=cause, fl=fl, lost=lost, spd=float(sp[j])))
                    c += k - i; i = k; continue
            else: c = 0; cat = None
            i += 1
    for e in EV:
        T[(e['cat'], e['cause'])][0] += 1; T[(e['cat'], e['cause'])][1] += e['lost']
        for x in e['fl']: T[(e['cat'], '  +' + x)][0] += 1; T[(e['cat'], '  +' + x)][1] += e['lost']
    print(f'c3m3 ({SUF}) lock-end causes: events / lost visible still<3s frames')
    for cat in 'ABC':
        tot = sum(v[1] for (c_, k), v in T.items() if c_ == cat and not k.startswith('  '))
        print(f'== {cat} total lost {tot}')
        for (c_, k), v in sorted(T.items(), key=lambda x: -x[1][1]):
            if c_ == cat: print(f'  {k:22s} ev {v[0]:4d} lost {v[1]:5d} ({100 * v[1] / max(tot, 1):4.1f}%)')
    os.makedirs(f'{N}/t35/res', exist_ok=True)
    json.dump(EV, open(f'{N}/t35/res/diag35_{SUF}.json', 'w'), indent=0)
    if NDRAW: draw(EV)


def draw(EV):
    from load import load
    from truth19 import truth_v19
    dd = f'{N}/t35/draw/diag'; os.makedirs(dd, exist_ok=True)
    by = collections.defaultdict(list)
    for e in EV: by[(e['cat'], e['cause'])].append(e)
    cache = {}
    for (cat, cause), L in sorted(by.items()):
        if cat == 'C': continue
        for e in sorted(L, key=lambda x: -x['lost'])[:NDRAW]:
            tag = e['tag']
            if tag not in cache:
                cache[tag] = (load(tag, f'{N}/t9/runs')['F'], [json.loads(l) for l in open(f'{ROWD}/{tag}.trk_rp_{SUF}.jsonl')],
                              {k: v for k, v in np.load(f'{N}/t19/truth/{tag}.truth19.npz').items()})
            F, rows, Z = cache[tag]; ims = []
            for i in (e['j'] - 1, e['j'], min(len(rows) - 1, e['j'] + 5)):
                bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]
                res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
                r = rows[i]
                if r['st'] == 'track':
                    if r.get('bb'): cv2.rectangle(res, tuple(r['bb'][:2]), tuple(r['bb'][2:]), (0, 0, 255), 2)
                    if r.get('u') is not None: cv2.circle(res, (int(r['u']), int(r['v'])), 6, (0, 0, 255), -1)
                cv2.putText(res, f"f{i} {r['st']} {r.get('dr')} {r.get('tr')} spd{Z['speed'][i]:.2f}", (4, 18), 0, 0.45, (255, 255, 255), 1)
                ims.append(np.hstack([bgr, res]))
            im = cv2.resize(np.vstack(ims), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{cat} {cause} {'+'.join(e['fl'])} lost {e['lost']} (before | end | +5)", (4, 12), 0, 0.4, (0, 255, 255), 1)
            p = f"{dd}/{cat}_{cause}_{tag}_f{e['j']}_lost{e['lost']}.jpg"; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)


if __name__ == '__main__':
    main()
