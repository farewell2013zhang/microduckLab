"""t7q/trk_q.py TAG SUF [F0 F1]: run the edge-motion tracker (eq.py, params from env Q_<NAME>=value) on a twin recording;
out t7q/out/TAG.trk_aligned_EQ{SUF}.jsonl in the t7h row format (score with score_q.py TAG aligned_EQ{SUF}).
'rs_ms' = the whole tracker per frame (epi + LK + discovery, without JPEG decode), 'net_ms' = its epi part."""
import sys, os, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
from common import frames, K
from eq import EdgeTracker, DEF
tag, suf = sys.argv[1], sys.argv[2]
f0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0; f1 = int(sys.argv[4]) if len(sys.argv) > 4 else None
P = {k: type(v)(os.environ['Q_' + k]) for k, v in DEF.items() if 'Q_' + k in os.environ}
print('params', P, flush=True)
import cv2; cv2.setNumThreads(1)
tr = EdgeTracker(K, P)
out = open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q/out/{tag}.trk_aligned_EQ{suf}.jsonl', 'w')
for fr in frames(tag, f0, f1):
    o = tr.update(fr)
    out.write(json.dumps({'i': fr['i'], 'sim_t': fr['sim_t'], 'st': o['st'], 'u': o['u'], 'v': o['v'], 'half': o['half'], 'score': None,
                          'misses': o['misses'], 'still': o['still'], 'ntg': o['ntg'], 'bb': o['bb'], 'net': o['ep'],
                          'rs_ms': round(o['ms'], 2), 'net_ms': round(o['epi_ms'], 2), 'q': tr.last}) + '\n')
    if fr['i'] % 1000 == 0: print(fr['i'], o['st'], flush=True)
out.close()
