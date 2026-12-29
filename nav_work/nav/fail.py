import json,sys,collections,numpy as np
for f,gs in [(a.split(":")[0],[int(x) for x in a.split(":")[1].split(",")]) for a in sys.argv[1:]]:
    R=[json.loads(l) for l in open(f+".jsonl") if l.startswith('{"d_odom')]
    for g in gs:
        rs=[r for r in R if r['goal']==g]; gw=rs[0]['goal_w']; t0=rs[0]['t']
        d=lambda r: np.hypot(r['truth'][0]-gw[0],r['truth'][1]-gw[1])
        m=collections.Counter(r['mode'].split()[0] for r in rs)
        samp=" ".join(f"{d(r):.2f}" for r in rs[::150])
        mcle=[np.hypot(r['mcl']['pose'][0]-r['truth'][0],r['mcl']['pose'][1]-r['truth'][1]) for r in rs if r.get('mcl') and r['mcl'].get('pose')] 
        rl=[r['route_len'] for r in rs[::150]]
        print(f"{f} 目标{g} 目标点({gw[0]:.2f},{gw[1]:.2f}) 起点({rs[0]['truth'][0]:.2f},{rs[0]['truth'][1]:.2f}) 终点({rs[-1]['truth'][0]:.2f},{rs[-1]['truth'][1]:.2f})")
        print(f"   距离每11s: {samp}\n   路线长: {[round(x,2) if x else None for x in rl]}\n   模式 {dict(m)}  <0.5m的时间 {sum(d(r)<0.5 for r in rs)/13.3:.0f}s")
