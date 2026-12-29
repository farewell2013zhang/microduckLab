import sys, os, math, numpy as np, cv2
MY = sys.argv[:]; sys.argv = [MY[0], MY[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/posts.py').read().split("\nif __name__ == '__main__':")[0])
i = int(MY[2]); prev = None; das = []; dcs = []; yawp = None
for k in range(i - 12, i + 1):
    C_, R_ = pose(fr[k][1] - LAT); im = cv2.imread(f'{CAM}/{fr[k][0]:05d}.jpg')
    L = lab(cv2.GaussianBlur(cv2.medianBlur(im, 5), (5, 5), 0))
    E = [(e[0], *side_cols(L, e)) for e in image_edges(im, R_)]
    yaw = math.degrees(math.atan2(R_[1, 0], R_[0, 0]))
    line = f'f{fr[k][0]} yaw {yaw:7.1f} edges {len(E)} az ' + ' '.join(f'{e[0]:.1f}' for e in E)
    if prev:
        for e in E:
            j = int(np.argmin([abs(wrap(e[0] - p[0])) for p in prev])); p = prev[j]
            das.append(wrap(e[0] - p[0])); dcs.append(max(np.linalg.norm(e[1] - p[1]), np.linalg.norm(e[2] - p[2])))
    print(line); prev = E
das, dcs = np.array(das), np.array(dcs)
print('nearest az diff abs pct', np.percentile(np.abs(das), [25, 50, 75]).round(2), 'colour diff pct', np.percentile(dcs, [25, 50, 75]).round(1))
