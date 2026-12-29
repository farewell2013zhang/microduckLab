import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61b')
import common61b as C, numpy as np, cv2
import corr61 as CR
st, tag, fr, oi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); ks = [int(x) for x in sys.argv[5].split(',')]
clip = C.clip_of(st, tag); objs = C.extra_objects(st, tag, fr); src, tr = objs[oi]; f0 = min(tr); m = tr[f0]
ys, xs = np.nonzero(m)
for k in ks:
    a, f, u, info = CR.corr(clip, f0, f0 + k, xs, ys)
    b = info['best']
    print(k, 'match %.2f fail %.2f unk %.2f' % (a.mean(), f.mean(), u.mean()), {q: (round(v, 2) if isinstance(v, float) else v) for q, v in info.items() if q != 'best'}, 'best med %.1f p90 %.1f' % (np.median(b[b < 1e8]) if (b < 1e8).any() else -1, np.percentile(b[b < 1e8], 90) if (b < 1e8).any() else -1))
    R_, t_ = clip.rel(f0, f0 + k); print('   t', np.round(t_ * 100, 2), 'cm')
# image mean colour per frame
for g in range(f0 - 9, f0 + 3): print(g, np.round(clip.img(g).reshape(-1, 3).mean(0), 1), np.round(np.median(clip.img(g).reshape(-1,3),0),1))
