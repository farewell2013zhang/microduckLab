"""c1: pose_h lag vs odom; truth target LOS/wall in SLAM grid with current vs lag-corrected transform."""
import json, math, sys, numpy as np
D="/Users/samsung-pc/MicroduckLab/nav_work/nav/"
def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi
def rel(p,q):
    dx,dy=q[0]-p[0],q[1]-p[1];c,s=math.cos(p[2]),math.sin(p[2]); return [c*dx+s*dy,-s*dx+c*dy,wrap(q[2]-p[2])]
def comp(p,d):
    c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*d[0]-s*d[1],p[1]+s*d[0]+c*d[1],wrap(p[2]+d[2])]
for s in range(8,14):
    b=open(D+f"g/x3_s{s}L3.jsonl.slam.grid","rb").read(); nl=b.index(b"\n"); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h["h"],h["w"])
    def wall(A,x,y):
        q=rel(A,[x,y,0]); i=int(math.floor((q[0]-h["x0"])/h["res"])); j=int(math.floor((q[1]-h["y0"])/h["res"]))
        return 0<=i<h["w"] and 0<=j<h["h"] and g[j,i]==1
    def los(A,o,q):
        d=math.hypot(q[0]-o[0],q[1]-o[1]); n=int(max(d-0.1,0)/0.025)
        return all(not wall(A,o[0]+k*0.025/d*(q[0]-o[0]),o[1]+k*0.025/d*(q[1]-o[1])) for k in range(1,n))
    G=[json.loads(l) for l in open(D+f"t1/x3_s{s}_t{s}.jsonl")]
    jit=[];jit2=[];blk=0;blk2=0;inw=0;nseen=0;Ayaw=[]
    for k in range(1,len(G)):
        g0,g1=G[k-1],G[k]
        A=comp(g1["odom"],rel(g1["pose_h"],[0,0,0])); A2=comp(g0["odom"],rel(g1["pose_h"],[0,0,0]))
        Ap=comp(g0["odom"],rel(g0["pose_h"],[0,0,0]))
        jit.append(abs(wrap(A[2]-Ap[2]))); Ayaw.append(A[2])
        if k>=2:
            Ap2=comp(G[k-2]["odom"],rel(g0["pose_h"],[0,0,0])); jit2.append(abs(wrap(A2[2]-Ap2[2])))
        o=g1["obs"]
        if o and not o.get("wrong"):
            nseen+=1; od=g1["odom"]; tt=g1["truth_tgt"]
            if not los(A,od,tt): blk+=1
            if not los(A2,od,tt): blk2+=1
            if wall(A,*tt): inw+=1
    jit=np.array(jit);jit2=np.array(jit2)
    print(f"s{s}: frame-to-frame yaw change of map transform: as used p99 {np.percentile(jit,99):.3f} max {jit.max():.3f} rad | lag-corrected p99 {np.percentile(jit2,99):.3f} max {jit2.max():.3f}; "
          f"seen {nseen}: truth LOS blocked {blk} ({blk/max(nseen,1):.1%}), lag-corr {blk2}; truth in wall {inw}")
