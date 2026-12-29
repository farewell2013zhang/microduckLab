"""t53/drawfix53.py TAG i,j,.. OUT.jpg: original | fixed | fixed with replaced region outlined (magenta)"""
import sys, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; tag = sys.argv[1]; fr = [int(x) for x in sys.argv[2].split(',')]
rows = []
for i in fr:
    o = cv2.imread(f'{N}/t34/runs/{tag}_frames/{i:06d}.jpg'); f = cv2.imread(f'{N}/t53/runs/{tag}_frames/{i:06d}.jpg'); g = f.copy()
    try:
        M = np.unpackbits(np.load(f'{N}/t53/rend/{tag}/m{i:06d}.npy'))[:640 * 360].reshape(640, 360).astype(np.uint8)
        cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(g, cs, -1, (255, 0, 255), 2)
    except FileNotFoundError: pass
    for im, t in ((o, f'{tag[-4:]} f{i} original'), (f, 'fixed (1 cm)'), (g, 'replaced region')):
        cv2.putText(im, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3); cv2.putText(im, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    rows.append(np.hstack([o, f, g]))
cv2.imwrite(sys.argv[3], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
