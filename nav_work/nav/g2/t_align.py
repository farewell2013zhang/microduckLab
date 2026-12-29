import sys, math, numpy as np, cv2, time
sys.argv = ['x', '9', '4', 'kappa']
src = open('bevpair.py').read().split('rows, tp = [], []')[0]
exec(src)
ks = sorted(fr)
for a in ks:
    for b in ks:
        if a >= b: continue
        t0 = time.time(); s, n, th, dfw, dlt = pair(a, b)
        tt = rel(fr[a][3], fr[b][3])
        print(a, b, f'score {s:.2f} n {n} est th {math.degrees(th):+6.1f} fw {dfw:+.2f} lt {dlt:+.2f} | true th {math.degrees(tt[0]):+6.1f} fw {tt[1]:+.2f} lt {tt[2]:+.2f} ov {ov(a,b):.2f} {time.time()-t0:.1f}s')
