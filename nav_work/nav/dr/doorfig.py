"""doorfig.py OUT.png MC.jsonl...: right-room doorway (world x 0.55-1.25, y -0.05-1.00), 5 cm cells. Per log two panels:
A = truth pose per frame, B = node start at truth, odometry (x level scale) inside the 2 m node (what SLAM can reach).
Truth obstacles dark grey; map obstacle cells green (within 7.5 cm of truth) / red (false), with 'hits/floor' counts;
pink = inside 0.13 m route inflation of a map obstacle; free run left (inflated) in the title."""
import json, sys, math, os, numpy as np, cv2
sys.path.insert(0,'/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/wt')
import truemap
occ,dt,tx0,ty0,tr=truemap.occ,truemap.dt,truemap.tx0,truemap.ty0,truemap.tr
R=0.05; X0=-5.0; XA,XB,YA,YB=0.55,1.25,-0.05,1.00; S=12  # px per cm/ ... 5 cm cell = 60 px
def tf(p,q): c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*q[0]-s*q[1], p[1]+s*q[0]+c*q[1]]
def rel(a,b):
    c,s=math.cos(a[2]),math.sin(a[2]); dx,dy=b[0]-a[0],b[1]-a[1]
    return [c*dx+s*dy,-s*dx+c*dy,(b[2]-a[2]+math.pi)%(2*math.pi)-math.pi]
SC={'L1':1.072,'L2':1.047,'L3':1.017}
def counts(f,mode):
    K=SC[[k for k in SC if k in f][0]]; nodes=[]; trav=0; last=None; ntrav=-1e9
    for l in open(f):
        if not l.startswith('{"d_odom'): continue
        d=json.loads(l); m=d.get('mcl'); od=d['odom']
        if last is not None: trav+=math.hypot(od[0]-last[0],od[1]-last[1])
        last=od
        if trav-ntrav>=2.0: nodes.append((od,d['truth'],{})); ntrav=trav
        if not m: continue
        nd=nodes[-1]
        if mode=='A': r=rel(nd[1],d['truth'])
        else: r=rel(nd[0],od); r=[r[0]*K,r[1]*K,r[2]]
        for k,key in ((1,'zh'),(0,'zf')):
            for p in m[key]:
                q=tf(r,p); e=nd[2].setdefault((math.floor(q[0]/R),math.floor(q[1]/R)),[0,0]); e[k]+=1
    C={}
    for od,tru,cells in nodes:
        for (i,j),e in cells.items():
            x,y=tf(tru,[(i+.5)*R,(j+.5)*R]); c=(math.floor((x-X0)/R),math.floor((y-X0)/R)); a=C.setdefault(c,[0,0]); a[0]+=e[0]; a[1]+=e[1]
    return C
def panel(C,title):
    W=int((XB-XA)*100*S/5*5/5); H=int((YB-YA)*100*S/5*5/5)
    W=int(round((XB-XA)/0.01))*S//5*5; H=int(round((YB-YA)/0.01))*S//5*5
    px=lambda x,y:(int((x-XA)/0.01*S/5*5/5*1), 0)
    sc=700
    W=int((XB-XA)*sc); H=int((YB-YA)*sc); img=np.full((H,W,3),255,np.uint8)
    P=lambda x,y:(int((x-XA)*sc),int((YB-y)*sc))
    for j in range(H):
        for i in range(0,W):
            pass
    # truth
    yy,xx=np.mgrid[0:H,0:W]; wx=XA+xx/sc; wy=YB-yy/sc
    ti=((wx-tx0)/tr).astype(int); tj=((wy-ty0)/tr).astype(int); img[occ[tj,ti]>0]=(90,90,90)
    ob={c for c,(f,h) in C.items() if h>=2 and 2*h>=f}
    M=np.zeros((200,200),bool)
    for c in ob:
        if 0<=c[0]<200 and 0<=c[1]<200: M[c[1],c[0]]=True
    dd=cv2.distanceTransform((~M).astype(np.uint8),cv2.DIST_L2,5)*R
    ci=((wx-X0)/R).astype(int); cj=((wy-X0)/R).astype(int)
    pink=(dd[cj,ci]<0.13+R/2)&(img[:,:,0]==255)
    img[pink]=(203,192,255)
    for (i,j) in ob:
        x0,y0=X0+i*R,X0+j*R
        if x0+R<XA or x0>XB or y0+R<YA or y0>YB: continue
        good=truemap.tdist(x0+R/2,y0+R/2)<=0.075
        col=(0,170,0) if good else (0,0,230)
        a=P(x0,y0+R); b=P(x0+R,y0); cv2.rectangle(img,(a[0]+2,a[1]+2),(b[0]-2,b[1]-2),col,3 if good else -1)
        f,h=C[(i,j)]
        if not good: cv2.putText(img,f'{h}/{f}',(a[0]+3,a[1]+22),0,0.36,(255,255,255),1)
    for g in np.arange(0.5,1.01,0.5):
        cv2.line(img,P(XA,g),P(XB,g),(255,150,0),1)
    cv2.line(img,P(1.0,YA),P(1.0,YB),(255,150,0),1)
    w=truemap.width(M)
    cv2.putText(img,f'{title} free {w[0]*100:.0f}/{w[1]*100:.0f}cm',(4,18),0,0.55,(200,0,0),2)
    return img
rows=[]
for f in sys.argv[2:]:
    n=f.split('/')[-1].replace('mc_','').replace('.jsonl','')
    a=panel(counts(f,'A'),n+' A truth'); b=panel(counts(f,'B'),n+' B node')
    rows.append(np.hstack([a,np.full((a.shape[0],8,3),0,np.uint8),b]))
out=np.vstack([np.vstack([r,np.zeros((8,r.shape[1],3),np.uint8)]) for r in rows])
cv2.imwrite(sys.argv[1],out); print(out.shape)
