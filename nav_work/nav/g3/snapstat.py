"""snapstat.py snap_sX.npz...: per query frame take the most familiar snapshot (lowest RIDF); accept when diff <= T and
diff x M <= the best diff among snapshots > 1.5 m from the chosen one. Right = chosen snapshot within RIGHT m of the
query (truth); queries that HAVE a snapshot within 1.0 m. Heading error on right accepts."""
import sys, numpy as np
RIGHT = 1.0
for T in (None,):
    pass
data = []
for f in sys.argv[1:]:
    z = np.load(f); data.append((z['P'], z['pos']))
allbest = []
for P, pos in data:
    for q in np.unique(P[:, 0]):
        r = P[P[:, 0] == q]
        b = r[np.argmin(r[:, 2])]
        far = [x for x in r if np.hypot(*(pos[int(x[1])] - pos[int(b[1])])) > 1.5]
        sec = min([x[2] for x in far], default=1e9)
        has = (r[:, 4] < 1.0).any()
        he = abs(np.degrees((b[3] - b[5] + np.pi) % (2 * np.pi) - np.pi))
        allbest.append((b[2], sec, b[4], has, he))
A = np.array(allbest)
print(f'queries {len(A)}, with a snapshot within 1 m {int(A[:,3].sum())}; best diff right(<1m) median {np.median(A[A[:,2]<RIGHT,0]):.1f}, wrong(>1.5m) median {np.median(A[A[:,2]>1.5,0]):.1f} p5 {np.percentile(A[A[:,2]>1.5,0],5):.1f}')
for T in (6, 8, 10, 12, 15, 20):
    for M in (1.0, 1.2, 1.5):
        acc = (A[:, 0] <= T) & (A[:, 0] * M <= A[:, 1])
        right = acc & (A[:, 2] < RIGHT); near = acc & (A[:, 2] >= RIGHT) & (A[:, 2] < 1.5); wrong = acc & (A[:, 2] >= 1.5)
        miss = ~acc & (A[:, 3] > 0)
        he = A[right, 4]
        print(f'T {T:3d} M {M:.1f}: right {right.sum():4d} near {near.sum():3d} WRONG {wrong.sum():3d} missed {miss.sum():4d}'
              + (f' | heading err median {np.median(he):.1f} p90 {np.percentile(he,90):.1f} max {he.max():.1f}' if len(he) else ''))
