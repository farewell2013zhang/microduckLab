"""t53v/vidpar.py: side-by-side video for the user: s217 3925-3965, original | T53n | T53p round 1 (removed parallel long edges) | T53p frozen (informative px)."""
import sys, subprocess, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53p')
import prb53 as P, numpy as np, cv2
tag = 't42v_l_s217'; a, b = 3925, 3965
clip = P.M.Clip(tag); S = dict(np.load(f'{P.M.N}/t53/seg/{tag}.seg44.npz'))
src = [('T53n', 'n_sp2'), ('T53p round 1', 'p1_sp2'), ('T53p frozen', 'p2_sp2')]
FR = {k: P.frames(s, tag) for k, s in src}
out = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53v'; tmp = f'{out}/fr'; os.makedirs(tmp, exist_ok=True)
def ov(img, regs, tm):
    im = img.copy(); H, W = im.shape[:2]
    for m in regs:
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        hatch = ((np.add.outer(np.arange(H), np.arange(W)) // 4) % 3 == 0) & m
        im[hatch] = (255, 0, 255)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (255, 0, 255), 2)
    t = cv2.resize(tm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (0, 220, 0), 1)
    return im
n = 0
for f in range(a, b + 1):
    if P.CL.clipped(tag, f): continue
    img = clip.img(f); tm = P.LK.truth_half(S, clip.Z, f, P.R4)
    pans = [img.copy()] + [ov(img, FR[k].get(f, []), tm) for k, _ in src]
    labs = ['original'] + [k for k, _ in src]
    for p, l in zip(pans, labs): cv2.putText(p, l, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(pans[0], f'f{f}', (6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    row = np.hstack([np.pad(p, ((0, 0), (0, 4), (0, 0)), constant_values=255) for p in pans])
    if row.shape[1] % 2: row = row[:, :-1]
    if row.shape[0] % 2: row = row[:-1]
    cv2.imwrite(f'{tmp}/{n:04d}.png', row); n += 1
mp4 = f'{out}/vid_parallel_s217_3925.mp4'
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '4', '-i', f'{tmp}/%04d.png', '-vf', 'scale=iw*2:ih*2:flags=neighbor', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', mp4], check=True)
print(n, mp4)
