"""t49/build_s49.py K: short-step flow cache (cache_s) for dev frames +-30 outside t48/cache (worker K of 2)"""
import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49')
import os, ref46 as M, core49 as C, devset48 as DS
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'; K = int(sys.argv[1]); clips = {}; n = 0
need = sorted(set((tag, f) for _, tag, a, b in DS.sets() for f in range(a - 30, b + 31)))
for i, (tag, f) in enumerate(need):
    if i % 2 != K: continue
    clips.setdefault(tag, M.Clip(tag))
    if 0 <= f < clips[tag].n and not os.path.exists(f'{C.CACHE48}/{tag}_{f:06d}.raw.npz'): C.steps(clips[tag], f); C._STEP.clear(); n += 1
print('BUILD DONE', K, n, flush=True)
