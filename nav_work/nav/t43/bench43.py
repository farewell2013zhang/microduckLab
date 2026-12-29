"""t43/bench43.py: time EdgeMotion.evidence on recorded frames (box mask from a c3c row), cProfile."""
import sys, json, numpy as np, cv2, cProfile, pstats, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import emo43
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
tag = sys.argv[1] if len(sys.argv) > 1 else 't9nb_l_s37'; I = int(sys.argv[2]) if len(sys.argv) > 2 else 616
rows = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t28/out/{tag}.trk_rp_c3c.jsonl')]
E = emo43.EdgeMotion(K)
for i in range(I - 16, I + 1):
    rgb = cv2.cvtColor(cv2.imread(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t39/runs/{tag}_frames/{i:06d}.jpg'), cv2.COLOR_BGR2RGB)
    E.push(rgb, rows[i]['sim_t'], False, np.eye(3), np.zeros(3))
    if i < I: E.commit()
bb = rows[I]['bb']; om = np.zeros(rgb.shape[:2], bool); om[bb[1]:bb[3] + 1, bb[0]:bb[2] + 1] = True
t0 = time.perf_counter(); n = 30
for _ in range(n): E._grad = None; ev = E.evidence(om, 1.0)
print('ms per call', (time.perf_counter() - t0) * 1000 / n, 'ne', ev.get('ne'), 'nocc', ev.get('nocc'))
cProfile.run('for _ in range(10): E._grad = None; E.evidence(om, 1.0)', '/tmp/claude-502/p43')
pstats.Stats('/tmp/claude-502/p43').sort_stats('tottime').print_stats(12)
