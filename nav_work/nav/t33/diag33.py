"""t33/diag33.py twin NAME CACHEDIR [ARMROWS] | sim NAME CACHEDIR SETTING: design 055 T33 step 1 - persistent false blobs of a net.
False blob (as t24/fbchain24): 8-conn component >= 64 full px of the raw net mask (before the F1 gate) with no pixel within the target
truth (twin: v19 outline +8 px; sim: mover pixels (target+rival) +8 px). Chain: a false blob continues the chain of the previous net frame's
false blob it overlaps (9 px dilation; the longest such chain). Per blob: chain id, running length, area, centroid, mean/max epi score
(cached scs = epi channel 0, net size), mean raw softmax q_lo (twin), frame noise unit q99 = p99 of epi outside the raw mask, camera turn.
twin: also attributes c3m3 wrong-lock frames (trk & ~on; t28/sc frames_TAG_rp_ARMROWS_v19.npz, lock u,v) to the chain under the lock at
the latest net frame <= i (lock point inside the blob dilated 9 px).
Writes res/chains_NAME_{twin|sim_SETTING}.json (chains >= 8) and prints a summary."""
import sys, glob, json, os, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; T33 = f'{N}/t33'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
K8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); K9 = np.ones((9, 9), np.uint8)


def frames_of(CD, tag):
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f); z = {k: z[k] for k in z.files}
        for j in range(int(z['n'])):
            i = int(z[f'i_{j}']); sh = tuple(z[f'shape_{j}'])
            m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(np.uint8)
            sc = z[f'scs_{j}'].astype(np.float32); q = z[f'q_lo_{j}'].astype(np.float32) / 255.0
            yield i, m, sc, q


def chains(tag, CD, excl, turn, lock=None):
    """excl(i, shape) -> uint8 exclusion mask (target +8 px). Returns blob list + per-net-frame lock chain ids."""
    blobs = []; prev = []; nid = [0]; lockc = {}
    for i, m, sc, q in frames_of(CD, tag):
        sh = m.shape; ex = excl(i, sh)
        sc_f = cv2.resize(sc, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST); q_f = cv2.resize(q, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST)
        out = sc_f[m == 0]; q99 = float(np.percentile(out, 99)) if out.size else 0.0
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8); cur = []
        for b in range(1, n):
            if st[b, cv2.CC_STAT_AREA] < 64: continue
            bl = lab == b
            if ex is not None and ex[bl].any(): continue
            d = cv2.dilate(bl.astype(np.uint8), K9) > 0
            best = None
            for (pd, pc, pid) in prev:
                if (pd & d).any() and (best is None or pc > best[0]): best = (pc, pid)
            if best is None: c, cid = 1, nid[0]; nid[0] += 1
            else: c, cid = best[0] + 1, best[1]
            cur.append((d, c, cid))
            e = sc_f[bl]
            blobs.append(dict(i=i, cid=cid, c=c, area=int(st[b, cv2.CC_STAT_AREA]), u=float(cen[b, 0]), v=float(cen[b, 1]),
                              bb=[int(x) for x in st[b, :4]], e=float(e.mean()), emax=float(e.max()), q=float(q_f[bl].mean()), q99=q99,
                              turn=float(turn(i))))
            if lock is not None:
                u, v = lock(i)
                if u is not None and 0 <= int(v) < sh[0] and 0 <= int(u) < sh[1] and d[int(v), int(u)]: lockc[i] = cid
        prev = cur
    return blobs, lockc


def summarize(blobs, key):
    """chains: cid -> length, frames, mean stats"""
    C = {}
    for b in blobs:
        k = (key, b['cid']); c = C.setdefault(k, dict(src=key, cid=b['cid'], n=0, i0=b['i'], i1=b['i'], e=[], emax=[], q=[], q99=[], turn=[], area=[], u=[], v=[], bb=[]))
        c['n'] = max(c['n'], b['c']); c['i1'] = b['i']
        for f in ('e', 'emax', 'q', 'q99', 'turn', 'area', 'u', 'v'): c[f].append(b[f])
        c['bb'].append(b['bb'])
    out = []
    for c in C.values():
        r = dict(src=c['src'], cid=c['cid'], n=c['n'], i0=c['i0'], i1=c['i1'], nb=len(c['e']))
        for f in ('e', 'emax', 'q', 'q99', 'turn', 'area', 'u', 'v'): r[f] = float(np.median(c[f]))
        r['e_gt_q99'] = float(np.mean(np.array(c['e']) > np.array(c['q99'])))
        r['turn_gt3'] = float(np.mean(np.array(c['turn']) > 3)); r['e_ge4'] = float(np.mean(np.array(c['e']) >= 4))
        r['imid'] = c['i0'] + (c['i1'] - c['i0']) // 2
        js = [j for j in range(len(c['e']))]; jm = len(js) // 2; r['bb_mid'] = c['bb'][jm]
        out.append(r)
    return out


def twin(name, CD, arm):
    sys.path.insert(0, f'{N}/t19/truth')
    allc = []; per_rec = []; aw_tot = aw_long = aw_long_birth = aw_any = 0; nfr = 0; blob_frames = []; rec_bf = {}
    for tag in TAGS:
        Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Rt = np.load(f'{N}/t19/res/rs_{tag}.npz')['Rt_cv']

        def excl(i, sh, Z=Z):
            poly = np.zeros(sh, np.uint8); P = Z['uvn'][i]; P = P[~np.isnan(P[:, 0])]
            if bool(Z['inview'][i] > 0) and len(P) >= 3:
                cv2.fillConvexPoly(poly, np.round(cv2.convexHull(P.astype(np.float32))).astype(np.int32), 1)
                return cv2.dilate(poly, K8)
            return None

        def turn(i, Rt=Rt):
            if i == 0: return 0.0
            return float(np.degrees(np.arccos(np.clip((np.trace(Rt[i].T @ Rt[i - 1]) - 1) / 2, -1, 1))))
        fz = None
        for d in ('t28/sc', 't29/sc', 't19/truth', f't33/sc'):
            f = f'{N}/{d}/frames_{tag}_rp_{arm}_v19.npz'
            if os.path.exists(f): fz = np.load(f); break
        lock = None
        if fz is not None:
            U, V, TRK = fz['u'], fz['v'], fz['trk']
            lock = lambda i: (U[i], V[i]) if (i < len(TRK) and TRK[i] and np.isfinite(U[i])) else (None, None)
        blobs, lockc = chains(tag, CD, excl, turn, lock)
        cs = summarize(blobs, tag); allc += cs
        nf = len(set(b['i'] for b in blobs)) if blobs else 0
        L = {c['cid']: c['n'] for c in cs}
        nnet = sum(int(np.load(f)['n']) for f in glob.glob(f'{CD}/{tag}.c*.npz')); nfr += nnet
        blob_frames += [(L[b['cid']], b['c']) for b in blobs]
        rec_bf[tag] = (int(sum(1 for b in blobs if L[b['cid']] >= 23)), int(nnet), len(blobs))
        if fz is not None:
            trk, on = fz['trk'], fz['on']; aw = trk & ~on; netf = sorted(set(int(k) for k in lockc) | set(b['i'] for b in blobs))
            # chain under the lock at the latest net frame <= i (only for net frames where a blob exists; else none)
            allnet = []
            for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
                z = np.load(f); allnet += [int(z[f'i_{j}']) for j in range(int(z['n']))]
            allnet = np.array(allnet); lc = np.full(len(trk), -1)
            for i in range(len(trk)):
                k = np.searchsorted(allnet, i, side='right') - 1
                if k >= 0: lc[i] = lockc.get(int(allnet[k]), -1)
            seg_start = None; segs = []
            for i in range(len(trk)):
                if aw[i] and seg_start is None: seg_start = i
                if (not aw[i] or i == len(trk) - 1) and seg_start is not None:
                    segs.append((seg_start, i if aw[i] else i - 1)); seg_start = None
            a_long = int(sum(1 for i in range(len(trk)) if aw[i] and lc[i] >= 0 and L.get(int(lc[i]), 0) >= 23))
            a_any = int(sum(1 for i in range(len(trk)) if aw[i] and lc[i] >= 0))
            a_birth = 0
            for s0, s1 in segs:   # segment counted when, within its first 8 camera frames, the lock sits on a long-chain blob
                ids = [int(lc[i]) for i in range(s0, min(s1 + 1, s0 + 8)) if lc[i] >= 0]
                if any(L.get(c, 0) >= 23 for c in ids): a_birth += s1 - s0 + 1
            aw_tot += int(aw.sum()); aw_long += a_long; aw_any += a_any; aw_long_birth += a_birth
            per_rec.append(dict(tag=tag, aw=int(aw.sum()), aw_on_falseblob=a_any, aw_on_long=a_long, aw_seg_born_long=a_birth))
            for c in cs:
                if c['n'] >= 23:
                    sel = [i for i in range(c['i0'], min(c['i1'] + 2, len(trk)))]
                    c['aw_on'] = int(sum(1 for i in sel if aw[i] and lc[i] == c['cid']))
    bf = np.array(blob_frames) if blob_frames else np.zeros((0, 2))
    longc = sorted([c for c in allc if c['n'] >= 23], key=lambda c: -c['n'])
    res = dict(name=name, net_frames=nfr, blobs_per_frame=len(bf) / max(nfr, 1),
               blobframes_run_ge23_per_frame=float((bf[:, 1] >= 23).sum() / max(nfr, 1)) if len(bf) else 0,
               blobframes_inlong_per_frame=float((bf[:, 0] >= 23).sum() / max(nfr, 1)) if len(bf) else 0,
               n_long=len(longc), aw_total=aw_tot, aw_on_falseblob=aw_any, aw_on_longchain=aw_long, aw_seg_born_longchain=aw_long_birth,
               per_rec=per_rec, rec_inlong=rec_bf, chains=[c for c in allc if c['n'] >= 8])
    json.dump(res, open(f'{T33}/res/chains_{name}_twin.json', 'w'))
    print(f"{name} twin: net frames {nfr}, false blobs/frame {res['blobs_per_frame']:.3f}, blob-frames in chains>=23 /frame {res['blobframes_inlong_per_frame']:.4f}, "
          f"running>=23 /frame {res['blobframes_run_ge23_per_frame']:.4f}, chains>=23: {len(longc)}")
    if aw_tot: print(f"c3m3 ({arm}) wrong-lock frames {aw_tot}: lock on a false blob {aw_any} ({100*aw_any/aw_tot:.1f}%), on a >=23 chain blob {aw_long} ({100*aw_long/aw_tot:.1f}%), AW segments born on >=23 chain {aw_long_birth} ({100*aw_long_birth/aw_tot:.1f}%)")
    for c in longc[:40]:
        print(f"  {c['src']:12s} n {c['n']:4d} f{c['i0']}-{c['i1']} area {c['area']:6.0f} uv ({c['u']:.0f},{c['v']:.0f}) e {c['e']:.2f} emax {c['emax']:.1f} "
              f"q99 {c['q99']:.2f} e>q99 {c['e_gt_q99']:.2f} e>=4 {c['e_ge4']:.2f} q {c['q']:.2f} turn {c['turn']:.2f} (>3: {c['turn_gt3']:.2f}) awon {c.get('aw_on', '-')}")


def sim(name, CD, st):
    sys.path.insert(0, f'{N}/t31'); import sim31
    allc = []; nfr = 0; nb = 0; inlong = 0; dom_stats = {}
    for D in sim31.DOMAINS:
        dn = dl = df = 0
        for q in sim31.seqs(D):
            tag = q.replace('/', '__') + '_' + st
            if not glob.glob(f'{CD}/{tag}.c*.npz'): continue
            Z = sim31.truth(q)

            def excl(i, sh, Z=Z):
                mv = Z['mv'][i].astype(np.uint8)
                if mv.shape != sh: mv = cv2.resize(mv, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST)
                return cv2.dilate(mv, K8) if mv.any() else None
            blobs, _ = chains(tag, CD, excl, lambda i: 0.0)
            cs = summarize(blobs, q); L = {c['cid']: c['n'] for c in cs}
            for c in cs: c['dom'] = D
            allc += cs
            nnet = sum(int(np.load(f)['n']) for f in glob.glob(f'{CD}/{tag}.c*.npz'))
            dn += nnet; df += len(blobs); dl += sum(1 for b in blobs if L[b['cid']] >= 23)
        dom_stats[D] = dict(net_frames=dn, blobs_per_frame=df / max(dn, 1), inlong_per_frame=dl / max(dn, 1),
                            n_long=sum(1 for c in allc if c.get('dom') == D and c['n'] >= 23))
        nfr += dn; nb += df; inlong += dl
    longc = sorted([c for c in allc if c['n'] >= 23], key=lambda c: -c['n'])
    res = dict(name=name, setting=st, net_frames=nfr, blobs_per_frame=nb / max(nfr, 1), inlong_per_frame=inlong / max(nfr, 1), domains=dom_stats,
               chains=[c for c in allc if c['n'] >= 8])
    json.dump(res, open(f'{T33}/res/chains_{name}_sim_{st}.json', 'w'))
    print(f"{name} sim {st}: net frames {nfr}, false blobs/frame {res['blobs_per_frame']:.3f}, blob-frames in chains>=23 /frame {res['inlong_per_frame']:.4f}, chains>=23 {len(longc)}")
    for D, s in dom_stats.items(): print(f"  {D:8s} netfr {s['net_frames']:6d} fb/fr {s['blobs_per_frame']:.3f} inlong/fr {s['inlong_per_frame']:.4f} chains>=23 {s['n_long']}")
    for c in longc[:25]:
        print(f"  {c['src']:34s} n {c['n']:3d} f{c['i0']}-{c['i1']} area {c['area']:6.0f} uv ({c['u']:.0f},{c['v']:.0f}) e {c['e']:.2f} q99 {c['q99']:.2f} e>q99 {c['e_gt_q99']:.2f} q {c['q']:.2f}")


if __name__ == '__main__':
    if sys.argv[1] == 'twin': twin(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 'c3c')
    else: sim(sys.argv[2], sys.argv[3], sys.argv[4])
