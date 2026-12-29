"""t53/ctl53.py RUNSDIR OUT.pkl TAG a b: frozen T51 on one chunk with frames from RUNSDIR (control: full 1 cm render vs composed fix)"""
import sys, os, pickle, shutil
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import eval51 as E, ref46 as M, seg51 as SG
M.RUNS = sys.argv[1]; tag = sys.argv[3]; a, b = int(sys.argv[4]), int(sys.argv[5])
clip = M.Clip(tag); cd = sys.argv[2] + '_cache'; shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
res, B = SG.run(clip, list(range(a, b + 1)), cd, log=lambda s: None, store=True)
fr = {f: [(oi, E.pk(o['track'][f])) for oi, o in res.items() if f in o['track'] and o['start'] <= f <= o['end']] for f in range(a, b + 1)}
pickle.dump(dict(tag=tag, a=a, b=b, frames=fr), open(sys.argv[2], 'wb')); shutil.rmtree(cd, ignore_errors=True); print('done', sys.argv[2])
