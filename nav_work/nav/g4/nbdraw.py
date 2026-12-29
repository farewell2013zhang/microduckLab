"""nbdraw.py OUT.png SEED:Q:S[:n,n..] ...: map frame (run's SLAM), the stored spin S and listed neighbours grey/blue,
the query at the accepted pose red and at its true pose green (truth: query placed via its own SLAM node)."""
import sys, os, math, numpy as np, cv2
MY = sys.argv[1:]
__file__ = os.path.realpath(__file__); _here = os.path.dirname(__file__)
src = open(os.path.join(_here, 'nb.py')).read().split('\nrows, NB')[0].replace('MY = sys.argv[1:]', '')
exec(src)
panels = []; cache = {}
for spec in MY[1:]:
    p = spec.split(':'); seed, q, s = int(p[0]), int(p[1]), int(p[2]); nbs = [int(x) for x in p[3].split(',')] if len(p) > 3 else []
    if seed not in cache:
        CL = clouds(seed); cache[seed] = (CL, tf_of(seed, CL))
    CL, TF = cache[seed]; Q, S = CL[q], CL[s]
    r = C[(C[:, 0] == seed) & (C[:, 1] == q) & (C[:, 2] == s)][0]
    _, th, d = search(Q, S, r[10], np.array([r[11], r[12]]))
    a, o, pn = TF[s]; xm = pn + rot(a) @ (d + S['ctr'] - o); thm = th + a
    aq, oq, pq = TF[q]; xt = pq + rot(aq) @ (Q['ctr'] - oq); tht = aq  # query by its own SLAM node (the true place)
    img = np.full((700, 700, 3), 255, np.uint8); c0 = (xm + xt) / 2
    px = lambda P: np.clip((P - c0) * 70 + 350, 0, 699).astype(int)
    def put(P, col):
        for x, y in px(P): cv2.circle(img, (int(x), 699 - int(y)), 1, col, -1)
    for n, col in [(s, (120, 120, 120))] + [(n, (230, 150, 60)) for n in nbs]:
        an, on, pnn = TF[n]; put((CL[n]['P'] + CL[n]['ctr'] - on) @ rot(an).T + pnn, col)
    put(Q['P'] @ rot(thm).T + xm, (0, 0, 230)); put(Q['P'] @ rot(tht).T + xt, (0, 170, 0))
    cv2.putText(img, f's{seed}{SUF} q{q} accepted on s{s} (grey); neighbours {nbs} blue; 10 m square', (5, 15), 0, 0.45, (0, 0, 0), 1)
    cv2.putText(img, 'query at accepted pose red, at its own SLAM pose green', (5, 33), 0, 0.45, (0, 0, 0), 1)
    panels.append(img)
cv2.imwrite(MY[0], np.hstack(panels))
