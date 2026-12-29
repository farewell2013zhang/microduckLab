import sys
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/probe93.py').read().split('for f in map')[0])
pans = []
for spec in sys.argv[2:]:
    f, area = map(int, spec.split(':'))
    F = C.build_F(clip, f, None, False); bl, _, _ = R9.frame_bodies(F)
    x = min(bl, key=lambda x: abs(x['area'] - area)); b = x['body']
    im = clip.img(f); im = cv2.resize(im, (M.W, M.H)) if im.shape[0] != M.H else im; p = im.copy()
    tex = b & F['tex']; sh = shared(F, b); ex = R9.owned_cont(F, b); fr = tex & ~sh & ~ex
    p[Q.ring_of(F, b)] = (255, 255, 0); p[tex & sh & ~ex] = (255, 0, 255); p[ex] = (0, 0, 255); p[fr] = (0, 255, 0)
    p[(cv2.dilate(b.astype(np.uint8), Q.K9) > 0) & ~b & ~F['tex']] //= 2
    ys, xs = np.nonzero(b); y0, y1, x0, x1 = max(ys.min() - 25, 0), ys.max() + 25, max(xs.min() - 25, 0), xs.max() + 25
    c1 = cv2.resize(im[y0:y1, x0:x1], (240, int(240 * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_NEAREST)
    c2 = cv2.resize(p[y0:y1, x0:x1], c1.shape[1::-1], interpolation=cv2.INTER_NEAREST); pans.append(np.hstack([c1, c2]))
w = max(q.shape[1] for q in pans); out = np.vstack([np.pad(q, ((0, 4), (0, w - q.shape[1]), (0, 0))) for q in pans])
fn = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/dev/free93_{clip.tag[-4:]}_{sys.argv[2].split(":")[0]}.png'; cv2.imwrite(fn, out); print(fn)
