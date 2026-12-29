"""t20/sum20.py (t20/sc first, then t19/truth) = t19/sum19b.py BASE ARM... : phase 2 table (TRUTH=v19, files t19/truth/frames_TAG_rp_ARM_v19.npz + truth/out/TAG.score_rp_ARM_v19_h.json)
pooled m17 line per arm and cmp vs BASE (vw / kept / AW-per-trk, better n/12)."""
import sys
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t18')
import m17
def load(a):
    R = {}
    for t in m17.RECS:
        for d in ('t22/sc', 't19/truth'):
            try: R[t] = m17.stats(f'{N}/{d}/frames_{t}_rp_{a}_v19.npz', f'{N}/{d}/out/{t}.score_rp_{a}_v19_h.json'); break
            except FileNotFoundError: pass
    return R
if __name__ == "__main__":
    b = sys.argv[1]; A = {a: load(a) for a in sys.argv[1:]}
    for a in A: print(m17.line(a, A[a]))
    for a in sys.argv[2:]: print(m17.cmp(A[b], A[a], b, a))
