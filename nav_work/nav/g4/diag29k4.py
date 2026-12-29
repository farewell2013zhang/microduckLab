# diag: for every accepted candidate of a live query, where its far query points land on the map grid, and how many
# query ToF RAYS (spin centre -> hit point) cross map obstacle cells (ray check; endpoint check = current v).
import os, sys, json, math, numpy as np
src = open(os.path.join(os.path.dirname(os.path.realpath(__file__)), 'reloc.py')).read()
src = src.split("if FSP and ok:")[0]
os.environ['NOLOG'] = '1'
exec(src)
import cv2
raw = open(f'{NAV}/g/gx4_s{mseed}{SUF}.jsonl.slam.grid', 'rb').read(); k_ = raw.index(b'\n')
gh = json.loads(raw[:k_]); G = np.frombuffer(raw[k_ + 1:], np.uint8).reshape(gh['h'], gh['w'])
DOB = cv2.distanceTransform((G != 1).astype(np.uint8), cv2.DIST_L2, 5) * gh['res']
def cellof(W):
    i_ = np.floor((W[:, 0] - gh['x0']) / gh['res']).astype(int); j_ = np.floor((W[:, 1] - gh['y0']) / gh['res']).astype(int)
    inb = (i_ >= 0) & (i_ < gh['w']) & (j_ >= 0) & (j_ < gh['h'])
    c = np.full(len(W), 3); c[inb] = G[j_[inb], i_[inb]]; d = np.zeros(len(W)); d[inb] = DOB[j_[inb], i_[inb]]
    return c, d
for x in sorted(cands, reverse=True):
    if x[0] < 0.8: continue
    f_, n_, sec_, si_, th_, d_ = x; tf_ = M['TF'][si_]; c_, s3 = math.cos(th_), math.sin(th_); Rm = np.array([[c_, -s3], [s3, c_]])
    W = np.array([to_map(tf_[:3], p) for p in Q['P'] @ Rm.T + d_ + M['CL'][si_]['ctr']])
    O = to_map(tf_[:3], d_ + M['CL'][si_]['ctr'])
    far = np.hypot(*Q['P'].T) >= 0.8
    c, dd = cellof(W)
    # rays: sample from 0.3 m to 0.15 m before the hit; a ray crossing an obstacle cell (dist < 0.025) = violation
    hits = 0; n = 0
    for w in W[far][::3]:
        L = np.hypot(*(w - O))
        if L < 0.6: continue
        t = np.arange(0.3, L - 0.15, 0.05) / L; S = O + np.outer(t, w - O)
        cs, ds = cellof(S); n += 1; hits += bool(np.any(cs == 1))
    pm = to_map(tf_[:3], Rm @ (np.array(fr[b][2][:2] if QS else oe_[:2]) - Q['ctr']) + d_ + M['CL'][si_]['ctr']) if False else O
    print(f"f {f_:.2f} cam {n_}/{sec_} stored {si_} spin ctr map ({O[0]:.2f},{O[1]:.2f}) | far pts: floor-free {np.mean((c==0)&(dd>0.10)) if False else np.mean(((c==0)&(dd>0.10))[far]):.3f} unknown {np.mean((c==3)[far]):.3f} obst {np.mean((c==1)[far]):.3f} | rays through obstacle {hits}/{n} = {hits/max(n,1):.3f}")
print('truth (map frame)', out['truth_map'])
