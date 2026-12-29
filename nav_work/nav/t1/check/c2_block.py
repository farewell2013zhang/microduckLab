"""c2: why is the true target's line of sight blocked in the SLAM grid? Uses lag-corrected pairing pose_h[k] <-> d_odom[k-1]
and truth[k-1]. Blocking cell -> world (via the same frame's truth pose) -> is truth occ / a view blocker (top>=0.25) there?"""
import json, math, sys, pickle, numpy as np, cv2
D="/Users/samsung-pc/MicroduckLab/nav_work/nav/"; D53="/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/"
T=np.load(D53+"truth_map.npz"); occ=T["occ"].astype(bool); r=float(T["res"]); X0=float(T["x0"]); Y0=float(T["y0"])
heights=json.load(open(D53+"truth_heights.json")); shapes=pickle.load(open(D53+"truth_shapes.pkl","rb"))
VR=0.02; view=np.zeros((int(7/VR),int(9/VR)),np.uint8); low=np.zeros_like(view)
for name,poly,mv in shapes:
    hb=heights.get(name)
    if hb is None: continue
    pts=np.round((poly-[X0,Y0])/VR).astype(np.int32)
    if hb[1]>=0.25 and hb[0]<=0.2: cv2.fillPoly(view,[pts],1)
    else: cv2.fillPoly(low,[pts],1)
def near(m,x,y,rad=0.1):
    i=int((x-X0)/VR);j=int((y-Y0)/VR);k=int(rad/VR)
    return m[max(0,j-k):j+k+1,max(0,i-k):i+k+1].any()
def nearocc(x,y,rad=0.1):
    i=int((x-X0)/r);j=int((y-Y0)/r);k=max(1,int(rad/r))
    return occ[max(0,j-k):j+k+1,max(0,i-k):i+k+1].any()
def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi
def rel(p,q):
    dx,dy=q[0]-p[0],q[1]-p[1];c,s=math.cos(p[2]),math.sin(p[2]); return [c*dx+s*dy,-s*dx+c*dy,wrap(q[2]-p[2])]
def comp(p,d):
    c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*d[0]-s*d[1],p[1]+s*d[0]+c*d[1],wrap(p[2]+d[2])]
tot={}
for s in range(8,14):
    b=open(D+f"g/x3_s{s}L3.jsonl.slam.grid","rb").read(); nl=b.index(b"\n"); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h["h"],h["w"])
    G=[json.loads(l) for l in open(D+f"t1/x3_s{s}_t{s}.jsonl")]
    c=dict(n=0,blk=0,view=0,low=0,occ=0,none=0,dpos=[])
    for k in range(1,len(G)):
        g1=G[k]; o=g1["obs"]
        if not(o and not o.get("wrong")): continue
        g0=G[k-1]; ph=g1["pose_h"]; od=g0["odom"]; trw=g0["rob_w"]
        A=comp(od,rel(ph,[0,0,0]))           # house->odom (lag-corrected)
        tt=G[k-1]["truth_tgt"]; o2=od
        # house->world using this frame's truth: world = trw o inv(ph)
        Wm=comp(trw,rel(ph,[0,0,0]))
        c["n"]+=1
        d=math.hypot(tt[0]-o2[0],tt[1]-o2[1]); n=int(max(d-0.1,0)/0.025)
        for kk in range(1,n):
            px=o2[0]+kk*0.025/d*(tt[0]-o2[0]); py=o2[1]+kk*0.025/d*(tt[1]-o2[1])
            q=rel(A,[px,py,0]); i=int(math.floor((q[0]-h["x0"])/h["res"])); j=int(math.floor((q[1]-h["y0"])/h["res"]))
            if 0<=i<h["w"] and 0<=j<h["h"] and g[j,i]==1:
                c["blk"]+=1; wpt=comp(Wm,[ (i+.5)*h["res"]+h["x0"], (j+.5)*h["res"]+h["y0"],0])
                if near(view,wpt[0],wpt[1]): c["view"]+=1
                elif near(low,wpt[0],wpt[1]): c["low"]+=1
                elif nearocc(wpt[0],wpt[1]): c["occ"]+=1
                else: c["none"]+=1
                c["dpos"].append(kk*0.025/d)
                break
    print(f"s{s}: seen {c['n']} blocked {c['blk']}: first blocking cell near a view blocker {c['view']}, near a LOW object {c['low']}, other truth occ {c['occ']}, nothing within 0.1 m {c['none']}; median position along ray {np.median(c['dpos']) if c['dpos'] else float('nan'):.2f}")
