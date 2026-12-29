import json,sys,numpy as np,cv2
# exdraw.py BASE OUTPNG: map snapshots + frontiers (targets numbered by rank) from slam_replay EXPLORE_AT
base,outp=sys.argv[1],sys.argv[2]
tiles=[]
for l in open(base+'.explore.jsonl'):
    r=json.loads(l);t=r['t']
    b=open(f"{base}.at{t:g}.grid" if f"{t:g}"!=str(t) else f"{base}.at{t}.grid",'rb').read() if False else None
    import glob
    fn=[f for f in glob.glob(base+'.at*.grid') if abs(float(f.split('.at')[-1][:-5])-t)<1e-6][0]
    b=open(fn,'rb').read();nl=b.index(b'\n');h=json.loads(b[:nl]);g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
    X0,Y0,S=-4.5,-3.5,60  # fixed map-frame window 9 x 7 m, 60 px/m
    im=np.full((7*S,9*S,3),200,np.uint8)
    col={0:(255,255,255),1:(40,40,40),2:(0,0,220),3:(200,200,200)}
    for k,cc in col.items():
        jj,ii=np.where(g==k)
        for i,j in zip(ii,jj):
            x=h['x0']+i*h['res'];y=h['y0']+j*h['res']
            px,py=int((x-X0)*S),int((Y0+7-y-h['res'])*S)
            cv2.rectangle(im,(px,py),(px+int(h['res']*S),py+int(h['res']*S)),cc,-1)
    def P(q): return (int((q[0]-X0)*S),int((Y0+7-q[1])*S))
    for n,f in enumerate(r['frontiers']):
        c=(0,160,0) if n==0 else (0,140,255)
        cv2.circle(im,P(f['target']),6 if n==0 else 4,c,-1); cv2.putText(im,f"{n}:{f['size']:.1f}",P(f['target']),0,0.4,(120,0,120),1)
    p=r['pose'];cv2.circle(im,P(p),7,(255,0,0),2);cv2.line(im,P(p),P([p[0]+0.3*np.cos(p[2]),p[1]+0.3*np.sin(p[2])]),(255,0,0),2)
    cv2.putText(im,f"t={t:.0f}s nodes {r['nodes']} frontiers {len(r['frontiers'])}",(5,15),0,0.5,(0,0,0),1)
    tiles.append(im)
while len(tiles)%2: tiles.append(np.full_like(tiles[0],255))
rows=[np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]
cv2.imwrite(outp,np.vstack(rows));print(outp)
