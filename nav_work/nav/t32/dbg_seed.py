import sys; sys.argv=[sys.argv[0]]+sys.argv[1:]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t32/try39.py').read().split("tag, f0")[0])
tag, i = sys.argv[1], int(sys.argv[2])
Z = dict(np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/truth/{tag}.truth19.npz'))
fr = next(common.frames(tag, i, i + 1)); rgb = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB)
tm = truth_v19(fr['bgr'], Z, i)[0]; ys, xs = np.nonzero(tm); u, v = xs.mean(), ys.mean()
print('truth px', tm.sum(), 'bbox', xs.min(), xs.max(), ys.min(), ys.max(), 'seed', round(u), round(v))
E = e39.E39(common.K, net='none'); tr = E.tr; tr.motion_marks = None
cut = tr._segment(rgb, u, v, np.zeros(2)); print('cut', None if cut is None else cut[0].sum())
if cut is not None:
    m, (x0, y0) = cut; m = tr._main_body(m); yy, xx = np.nonzero(m); half = int(np.ceil(max(np.ptp(xx), np.ptp(yy)) / 2)) + 1
    print('half', half, 'edge', xx.min() == 0 or yy.min() == 0 or xx.max() == m.shape[1] - 1 or yy.max() == m.shape[0] - 1)
    from tracker import colour_index
    col = tr._colour_model(rgb, m, x0, y0); lk = col[colour_index(cv2.GaussianBlur(rgb, (5, 5), 0)[y0:y0 + m.shape[0], x0:x0 + m.shape[1]])] > 0.5
    print('distinct', lk[m > 0].mean())
    im = fr['bgr'].copy(); full = np.zeros(tm.shape, np.uint8); full[y0:y0+m.shape[0], x0:x0+m.shape[1]] = m
    cv2.drawContours(im, cv2.findContours(tm.astype(np.uint8), 0, 1)[0], -1, (0,255,0), 2); cv2.drawContours(im, cv2.findContours(full, 0, 1)[0], -1, (255,0,0), 2)
    cv2.imwrite(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t32/draw/dbgseed_{tag}_f{i}.jpg', np.hstack([fr['bgr'], im]))
