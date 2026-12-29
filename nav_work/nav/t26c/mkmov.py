"""t21/mkmov.py S0 S1: leashed (5 m) mover files t21/mover_l_sSEED.json for seeds S0..S1 whose robot start is >= 0.3 m from every t6z/zones_a zone."""
import sys, json, subprocess, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; PY = sys.executable
Z = json.load(open(f'{N}/t6z/zones_a.json')); P = [np.array(z['poly'], np.float32) for z in Z['zones']]
ok = []
for s in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    st = subprocess.run([PY, f'{N}/e/start.py', str(s)], capture_output=True, text=True).stdout.strip()
    x, y, _ = map(float, st.split(','))
    d = min(-cv2.pointPolygonTest(q, (x, y), True) for q in P)
    if d < 0.3: print(s, st, 'skip: zone distance %.2f' % d); continue
    subprocess.run([PY, f'{N}/t2/mover_path.py', str(s), st, f'{N}/t26c/mover_raw_s{s}.json'], check=True, capture_output=True)
    print(subprocess.run([PY, f'{N}/t26c/mover_t21.py', str(s), f'{N}/t26c/mover_l_s{s}.json', '5'], capture_output=True, text=True).stdout.strip(), 'zone d %.2f' % d)
    ok.append(s)
print('OK', ok)
