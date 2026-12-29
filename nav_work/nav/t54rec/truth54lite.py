"""t54rec/truth54lite.py TAG: for STILL / PEER runs (no tracker, no follow rows, so t34/truth_17 + truth21 cannot run): minimal t34/truth/TAG.truth19.npz with the
per-frame render sim time (load.py F['sim_t'], as the other truth files) -> what render44 reads. Marker key lite=1 (no box truth, no score keys)."""
import sys, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/runs'
for tag in sys.argv[1:]:
    D = load(tag, RUNS); T = np.asarray(D['F']['sim_t'], float)
    np.savez_compressed(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/truth/{tag}.truth19.npz', sim_t=T, lite=np.int8(1))
    print(tag, len(T), T[0], T[-1], 'monotone', bool(np.all(np.diff(T) >= 0)))
