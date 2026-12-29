import json, math, sys, numpy as np
R=[json.loads(l) for l in open(sys.argv[1])]
w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
print("fields example", {k:R[100][k] for k in ("j","tgt","vel","head","policy","tof_yaw","odom_yaw","truth_yaw")})
ph=[]
for r in R:
    if not ph or ph[-1][0]!=r["cmd"]["phase"]: ph.append((r["cmd"]["phase"],[]))
    ph[-1][1].append(r)
for name,rs in ph:
    t=np.array([r["sim"] for r in rs]); t-=t[0]
    j=np.array([r["j"] for r in rs]); c=np.array([r["cmd"]["yaw"] for r in rs]); tg=np.array([r["tgt"] for r in rs])
    hy=np.array([w(r["tof_yaw"]) for r in rs])  # tof yaw rel trunk?
    ty=np.array([r["truth_yaw"] for r in rs]); oy=np.array([r["odom_yaw"] for r in rs])
    v=np.array([r["vel"] or 0 for r in rs])
    s=f"{name:12s} n{len(rs)} cmd_end {c[-1]:+.2f} j_end {j[-1]:+.3f} tgt_end {tg[-1]:+.3f} tofyaw_end {hy[-1]:+.3f} |vel|max {np.abs(v).max():.2f} truthyaw {w(ty[-1]-ty[0]):+.2f} odomyaw {w(oy[-1]-oy[0]):+.2f} fallen {any(r['fallen'] for r in rs)} trunk_dxy {math.hypot(rs[-1]['trunk'][0]-rs[0]['trunk'][0],rs[-1]['trunk'][1]-rs[0]['trunk'][1]):.2f}"
    if name.startswith("step") or name.startswith("big"):
        j0=j[0]; d=j[-1]-j0
        if abs(d)>0.05:
            k10=np.argmax(np.abs(j-j0)>=0.1*abs(d)); k90=np.argmax(np.abs(j-j0)>=0.9*abs(d))
            dj=np.diff(j)/np.maximum(np.diff(t),1e-3)
            s+=f" | t10 {t[k10]:.2f} t90 {t[k90]:.2f} s, peak speed {np.abs(dj).max():.2f} rad/s"
    if name.startswith("sine"):
        # lag by cross-correlation of j vs cmd
        best=None
        for L in range(0,40):
            e=np.mean((j[L:]-c[:len(c)-L])**2) if L else np.mean((j-c)**2)
            if best is None or e<best[1]: best=(L,e)
        dt=np.median(np.diff(t))
        s+=f" | lag {best[0]*dt*1000:.0f} ms rms {math.sqrt(best[1]):.3f} amp j {np.ptp(j[len(j)//4:])/2:.2f}"
    print(s)
# tof yaw vs j relation
a=np.array([r["j"] for r in R]); b=np.array([w(r["tof_yaw"]) for r in R])
print("tof_yaw - j: median", np.median(b-a), "p5/p95", np.percentile(b-a,5), np.percentile(b-a,95))
