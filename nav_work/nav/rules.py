# offline: apply old vs new merge rules to recorded v7 counts; truth check in world frame
import json,sys,numpy as np,cv2
D="/Users/samsung-pc/MicroduckLab/vision-sim/debug/"
T=np.load(D+"design_053/truth_map.npz"); occ,tres,tx0,ty0=T["occ"],float(T["res"]),float(T["x0"]),float(T["y0"])
dist=cv2.distanceTransform((1-occ.astype(np.uint8)),cv2.DIST_L2,5)*tres
hx,hy,hd=[float(v) for v in open("h2w_s12L2.txt").read().split(",")]; a=np.radians(hd); c,s=np.cos(a),np.sin(a)
b=open("map_s12L2.jsonl.slam.grid","rb").read(); nl=b.index(b"\n"); H=json.loads(b[:nl]); base=np.frombuffer(b[nl+1:],np.uint8).reshape(H["h"],H["w"])
def old(bs,f,o,d):
    if bs==3 and o>=3 and o>=f: return 1
    if bs==3 and d>=4 and d>f: return 2
    if bs==3 and f>=2: return 0
    if bs==0 and o>=3 and o>=2*f: return 1
    if bs==1 and f>=8 and o==0: return 0
def new(bs,f,o,d):
    if bs==3 and o>=3 and o>=f: return 1
    if bs==3 and d>=4 and d>f: return 2
    if bs==3 and f>=2 and f>=8*o: return 0
    if bs==0 and o>=3 and o>=2*f: return 1
    if bs==1 and f>=8 and f>=8*o: return 0
for fn in sys.argv[1:]:
    raw=open(fn,"rb").read(); nl=raw.index(b"\n"); h=json.loads(raw[:nl]); n=np.frombuffer(raw[nl+1:],np.uint16).reshape(h["h"],h["w"],3)
    assert (h["w"],h["h"])==(H["w"],H["h"])
    out=[]
    for name,rule in (("旧",old),("新",new)):
        st={"未知→地面":0,"未知→地面(压真障碍)":0,"障碍→地面":0,"障碍→地面(压真障碍)":0}
        for j in range(h["h"]):
            for i in range(h["w"]):
                f,o,d=map(int,n[j,i]); 
                if f+o+d==0: continue
                k=rule(int(base[j,i]),f,o,d)
                if k!=0: continue
                x=H["x0"]+(i+.5)*H["res"]; y=H["y0"]+(j+.5)*H["res"]
                wx,wy=hx+c*x-s*y,hy+s*x+c*y
                ti=min(max(int((wx-tx0)/tres),0),occ.shape[1]-1); tj=min(max(int((wy-ty0)/tres),0),occ.shape[0]-1)
                on=dist[tj,ti]<0.025
                key="未知→地面" if base[j,i]==3 else "障碍→地面"
                st[key]+=1; st[key+"(压真障碍)"]+=on
        out.append(f"{name}: "+", ".join(f"{k} {v}" for k,v in st.items()))
    print(fn.split(".")[0]); [print("   "+o) for o in out]
