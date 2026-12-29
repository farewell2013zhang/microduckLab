import sys; sys.path.insert(0,'check')
from recon import *
run=sys.argv[1]; box=[float(v) for v in sys.argv[2].split(',')]
b=open(run+'.jsonl.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); G=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w']).copy()
try:
    wm=np.frombuffer(open(run+'.jsonl.slam.walk','rb').read(),np.uint8).reshape(h['h'],h['w'])>0
    G[wm&(G==1)]=0
except Exception as e: print('no walk',e)
n,lab,st,_=cv2.connectedComponentsWithStats((G==1).astype(np.uint8),connectivity=8)
for k in range(1,n):
    if st[k,4]<=3: G[lab==k]=5
fr,lab,frm,opn=frontiers(G,(h['x0'],h['y0']))
tx,ty,d=[float(v) for v in open(run+'.h2w').read().split(',')]; an=np.radians(d); c,s=np.cos(an),np.sin(an)
W=lambda x,y:(c*x-s*y+tx,s*x+c*y+ty)
for size,x,y,k in sorted(fr,reverse=True):
    wx,wy=W(x,y); tag='*' if box[0]<=wx<=box[1] and box[2]<=wy<=box[3] else ''
    print(f"group size {size:.2f} centroid world ({wx:.2f},{wy:.2f}) {tag}")
# all frontier cells in box (any group size)
jj,ii=np.where(frm); 
pts=[W(h['x0']+(i+.5)*0.05,h['y0']+(j+.5)*0.05) for j,i in zip(jj,ii)]
inb=[p for p in pts if box[0]<=p[0]<=box[1] and box[2]<=p[1]<=box[3]]
print('frontier cells in box (any group):',len(inb), [(round(a,2),round(b_,2)) for a,b_ in inb][:40])
