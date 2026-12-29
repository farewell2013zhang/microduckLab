"""probe2.py SET TAG FRAME [OBJ ...]: run pf61d evaluate_object on the objects of the chunk containing FRAME (all if no OBJ)"""
import sys, pickle, json, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61d')
import pf61d as D, common61b as C, numpy as np
st, tag, fr = sys.argv[1], sys.argv[2], int(sys.argv[3]); want = [int(x) for x in sys.argv[4:]]
clip = C.clip_of(st, tag); NR = D.P.newregs(st, tag)
for fn in C.chunk_files(st, tag):
    A = pickle.load(open(fn, 'rb'))
    if A['a'] <= fr <= A['b']: break
src = C.objsrc(A); tracks = {}; EX = {}
for f, v in A['frames'].items():
    for oi, p in v:
        u = C.up(p); tracks.setdefault(oi, {})[f] = u; EX[f] = EX.get(f, np.zeros((C.H, C.W), bool)) | u
excl_of = lambda f: EX.get(f, np.zeros((C.H, C.W), bool))
for oi, tr in tracks.items():
    if want and oi not in want: continue
    J = []; t0 = time.time()
    if oi in src:
        fs = sorted(tr) if src[oi] == 'S3' else [min(tr)]
        k = D.evaluate_object(clip, oi, src[oi], tr, J, fs, src[oi], excl_of, False)
    else:
        jf = [f for f in sorted(tr) if not ((tr[f] & NR.get(f, np.zeros((C.H, C.W), bool))).sum() >= 0.3 * tr[f].sum())]
        k = D.evaluate_object(clip, oi, 'main', tr, J, jf, 'main', excl_of, len(jf) < len(tr)) if jf else None
    print('OBJ', oi, src.get(oi, 'main'), min(tr), max(tr), 'out', 'all' if k is None else sorted(k), '%.1fs' % (time.time() - t0))
    for j in J:
        i = j['info']; print('  ', j['f'], j['keep'], j['why'][:150], {q: i[q] for q in ('n', 'chg', 'st_st', 'st_pres', 'st_pm', 'st_ps', 'st_rr', 'st_rm', 'st_rs', 'st_rc', 'st_cm', 'st_cs', 'st_sb', 'cb_rc', 'cb_bc') if q in i})
