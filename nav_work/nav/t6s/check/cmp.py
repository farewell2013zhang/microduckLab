import json,sys,collections,re,statistics
def RR(n): return "/Users/samsung-pc/MicroduckLab/nav_work/nav/"+("t5b" if n.startswith("t5") else "t6s")+"/runs/"
def run(n):
    kt=collections.Counter(); lab=collections.Counter(); prev=None; ds_n=0; refl=0.0; gl=0.0
    for l in open(RR(n)+n+".jsonl"):
        try:q=json.loads(l)
        except: continue
        t=q.get("sim_t")
        if t is None: continue
        k=(q.get("nav") or {}).get("kind")
        dt=min(t-prev,0.5) if prev is not None else 0
        prev=t
        kt[k]+=dt
        d=q.get("ds")
        if d and isinstance(d,dict):
            lab[d["l"]]+=dt
    lg=open(RR(n)+"log_"+n+".txt").read()
    m=re.search(r"walked ([0-9.]+) m, goals (\d+)",lg); cov=re.search(r"coverage of reachable floor ([0-9.]+)",lg)
    fr=re.search(r"\('frontier', 'reached'\): (\d+)",lg)
    return kt,lab,m.groups() if m else None,float(cov.group(1)) if cov else None
for v in ["t5c2","t6a"]:
  agg=collections.Counter();labs=collections.Counter();W=[];C=[]
  for lu in "lu":
    for s in range(8,14):
      kt,lab,m,c=run(f"{v}_{lu}_s{s}")
      agg.update(kt);labs.update(lab);W.append(float(m[0]));C.append(c)
  tot=sum(agg.values())
  print(v,"time by kind (s/run)",{str(k):round(x/12) for k,x in agg.items()},"walked m",round(statistics.mean(W),1),"cov",round(statistics.mean(C),1))
  if labs: print("  ds labels s/run",{k:round(x/12,1) for k,x in labs.most_common()})
import numpy as np
print("per-run: dcov, dwalk, refuse_s, vp_drop")
X=[];Y=[]
for lu in "lu":
  for s in range(8,14):
    a=run(f"t5c2_{lu}_s{s}");b=run(f"t6a_{lu}_s{s}")
    rf=sum(v for k,v in b[1].items() if k.startswith("refuse")|0 or k.startswith("glance_stop"))
    dc=b[3]-a[3];dw=float(b[2][0])-float(a[2][0])
    print(lu,s,round(dc,1),round(dw,1),round(rf),"frontier s",round(b[0]['frontier']-a[0]['frontier']),"loop+home",round(b[0]['loop']+b[0]['home']-a[0]['loop']-a[0]['home']))
    X.append(dc);Y.append(rf)
print("corr dcov vs refuse_s",np.corrcoef(X,Y)[0,1])
D=[];E=[];W=[];F=[]
for lu in "lu":
  for s in range(8,14):
    a=run(f"t5c2_{lu}_s{s}");b=run(f"t6a_{lu}_s{s}")
    D.append(b[3]-a[3]);W.append(float(b[2][0])-float(a[2][0]))
    E.append(sum(b[0][k] for k in('frontier','loop','home'))-sum(a[0][k] for k in('frontier','loop','home')))
    F.append(b[0]['follow']-a[0]['follow'])
print("corr dcov~dexplore_s",np.corrcoef(D,E)[0,1],"~dwalk",np.corrcoef(D,W)[0,1],"~dfollow_s",np.corrcoef(D,F)[0,1], "mean dexplore s",np.mean(E),"mean dfollow",np.mean(F))
