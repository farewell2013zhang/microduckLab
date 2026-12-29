import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import twin_eval7t as E
tag = sys.argv[1]; F, Z, pose, mv, still = E.setup(tag)
for i in map(int, sys.argv[2:]):
    bgr = cv2.imread(F['path'][i]); hm = E.box_mask(bgr)
    y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
    a = bgr.copy(); b = bgr.copy(); b[hm] = (255, 0, 255)
    cv2.rectangle(b, (max(0,x0-20), max(0,y0-20)), (x1+20, y1+20), (0,255,0), 1)
    cv2.imwrite(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7v/draw/peek_{tag}_{i}.jpg', np.hstack([a, b]))
