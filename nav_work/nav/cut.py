import numpy as np,json,cv2,sys
run,gi,s,gl=sys.argv[1],int(sys.argv[2]),[float(v) for v in sys.argv[3].split(',')],[float(v) for v in sys.argv[4].split(',')]
b=open('map_s12L2.jsonl.slam.grid','rb').read();nl=b.index(b'\n');h=json.loads(b[:nl]);base=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
x0,y0,r=h['x0'],h['y0'],0.05
import os
base=base.copy()
if os.environ.get('LONE'):
    ob=(base==1).astype(np.uint8); nb=cv2.filter2D(ob,-1,np.ones((3,3),np.float32),borderType=cv2.BORDER_CONSTANT); base[(ob==1)&(nb==1)]=3
g=base.copy()
for x,y,k in json.load(open(f'{run}.jsonl.upd{gi}.json')): g[int((y-y0)/r),int((x-x0)/r)]=int(k)
b=open(f'{run}.jsonl.upd.counts','rb').read();nl=b.index(b'\n');C=np.frombuffer(b[nl+1:],np.uint16).reshape(h['h'],h['w'],3)
def lab(g):
    ob=(g==1).astype(np.uint8);d=cv2.distanceTransform(1-ob,cv2.DIST_L2,5)*r
    dr=(g==2).astype(np.uint8);dd=cv2.distanceTransform(1-dr,cv2.DIST_L2,5)*r
    return cv2.connectedComponents(((d>0.155)&(dd>0.235)).astype(np.uint8),connectivity=4)[1]
def near(L,p):
    j,i=int((p[1]-y0)/r),int((p[0]-x0)/r)
    for rr in range(0,11):
        sub=L[max(j-rr,0):j+rr+1,max(i-rr,0):i+rr+1]
        v=sub[sub>0]
        if len(v): return np.bincount(v).argmax()
    return 0
L=lab(g); a,c=near(L,s),near(L,gl); print('regions',a,c)
pocket=(L==a)
dpk=cv2.distanceTransform((~pocket).astype(np.uint8),cv2.DIST_L2,5)*r
cand=np.argwhere(((g==1)|(g==2))&(dpk<0.4))
fix=[]
for j,i in cand:
    g2=g.copy();g2[j,i]=0;L2=lab(g2)
    if near(L2,s)==near(L2,gl): fix.append((j,i))
print('single cells whose removal reconnects:',len(fix))
for j,i in fix[:20]:
    print(f'  ({x0+(i+.5)*r:.2f},{y0+(j+.5)*r:.2f}) base {base[j,i]} now {g[j,i]} counts floor/obst/drop {C[j,i].tolist()}')
# pairs if none
if not fix:
    print('none single; obstacle cells along pocket edge with counts:')
    for j,i in cand[:0]: pass
