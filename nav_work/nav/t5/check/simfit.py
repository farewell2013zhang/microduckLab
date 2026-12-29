"""node error after rigid fit vs after similarity fit (scale free): is the node error rise a map scale error?"""
import json, glob, numpy as np
for pat in ['/Users/samsung-pc/MicroduckLab/nav_work/nav/t4/runs/t4d_[lu]_s*.jsonl.slam.json', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/t5d_[lu]_s*.jsonl.slam.json']:
    for fn in sorted(glob.glob(pat)):
        S = json.load(open(fn)); N = [n for n in S['nodes'] if n['truth']]
        P = np.array([n['pose'][:2] for n in N]); Q = np.array([n['truth'][:2] for n in N])
        pc, qc = P.mean(0), Q.mean(0); A = P - pc; B = Q - qc
        U, Sv, Vt = np.linalg.svd(A.T @ B); Rm = (U @ Vt).T
        e_r = np.hypot(*((A @ Rm.T) - B).T)
        s = Sv.sum() / (A ** 2).sum()
        e_s = np.hypot(*((s * A @ Rm.T) - B).T)
        print(f"{fn.split('/')[-1][:9]}: rigid mean {e_r.mean()*100:.1f} max {e_r.max()*100:.1f} | sim scale {s:.4f} mean {e_s.mean()*100:.1f} max {e_s.max()*100:.1f} | slam scale {S.get('scale'):.4f} | loops {sum(e['loop'] for e in S['edges'])}")
