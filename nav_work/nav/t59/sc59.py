"""t59/sc59.py: common setup of the T59 scorers (import FIRST): module search path as the T58 scorer (seg44, t53/e51, t58 read-only) + t59,
every eval path re-pointed into t59/root (see linkroot59.py), truth from truth59, camera-inside-mover frames of the T59 twin tags
(res/inside59.json, inside59.py) added to clip51.EV (excluded +-2 frames, like s217 / s218)."""
import sys, os, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; ROOT = f'{D}/root'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', D): sys.path.insert(0, p)
import ref46 as M, render44 as R4, clip51 as CL, eval53 as E
assert E.__file__.startswith(f'{N}/t58') and M.__file__.startswith(f'{N}/t53/e51')
M.N = ROOT; M.RUNS = f'{ROOT}/t53/runs'; R4.RUNS = f'{ROOT}/t34/runs'; E.N = ROOT
import truth59 as TR; TR.patch(M)
if os.path.exists(f'{D}/res/inside59.json'):
    for t, ev in json.load(open(f'{D}/res/inside59.json')).items(): CL.EV[t] = [tuple(e) for e in ev]
