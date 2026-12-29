"""t54rec/stats54.py TAG...: frames, mover visibility, moving segments (truth: mover moving = speed > 0.1 m/s or |yaw rate| > 15 deg/s; segment = run of moving
samples, gaps < 1 s merged, >= 1 s long), visible-moving frames, longest still period, near-plane look (smallest box distance with mask)."""
import sys, numpy as np, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import render44 as R
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t54rec'; R.RUNS = f'{N}/runs'
for tag in sys.argv[1:]:
    S = np.load(f'{N}/seg/{tag}.seg44.npz'); T = S['sim_t']; npx = S['npx']; n = len(T)
    mt, mx, my, myaw = R.mover_track(tag)
    sp = np.hypot(np.gradient(np.interp(T, mt, mx), T), np.gradient(np.interp(T, mt, my), T))
    yr = np.degrees(np.gradient(np.interp(T, mt, myaw), T))
    mv = (sp > 0.1) | (np.abs(yr) > 15); vis = npx >= 30
    idx = np.where(mv)[0]; segs = []
    for i in idx:
        if segs and T[i] - T[segs[-1][1]] < 1.0: segs[-1][1] = i
        else: segs.append([i, i])
    segs = [s for s in segs if T[s[1]] - T[s[0]] >= 1.0]
    vsegs = [s for s in segs if vis[s[0]:s[1] + 1].sum() >= 8]
    still = ~mv; best = 0; a = None
    for i in range(n):
        if still[i] and a is None: a = i
        if (not still[i] or i == n - 1) and a is not None: best = max(best, T[i] - T[a]); a = None
    print(f'{tag}: frames {n}, duration {T[-1]-T[0]:.0f} s, mover mask >= 30 px in {vis.sum()} ({100*vis.mean():.1f} %), moving frames {mv.sum()} ({100*mv.mean():.1f} %), '
          f'visible-moving {(mv&vis).sum()}, moving segments (>= 1 s) {len(segs)}, with >= 8 visible frames {len(vsegs)}, longest still period {best:.0f} s, '
          f'pok {S["pok"].mean()*100:.0f} %, max mask px {npx.max()}, frames with mask touching image border {int(((S["mb"][:,0]==0)|(S["mb"][:,1]==0)|(S["mb"][:,2]>=359)|(S["mb"][:,3]>=639)).sum())}')
