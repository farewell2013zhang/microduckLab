import sys, os, math, numpy as np
MY = sys.argv[:]; sys.argv = [MY[0], MY[1]]
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/posts.py').read().split("\nif __name__ == '__main__':")[0]
exec(src)
i = int(MY[2]); idx = list(range(i - WIN + 1, i + 1))
print('frames', [fr[k][0] for k in idx][:5], '... times', round(fr[idx[-1]][1] - fr[idx[0]][1], 2), 's')
C0, _ = pose(fr[idx[0]][1] - LAT); C1, _ = pose(fr[idx[-1]][1] - LAT); print('travel', np.round(C1 - C0, 2))
posts, _, ntr = window_posts(i)
print(WHY)
print('posts', len(posts))
