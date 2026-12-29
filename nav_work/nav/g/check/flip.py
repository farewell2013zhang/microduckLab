import sys; sys.path.insert(0,'check')
from recon import *
run=sys.argv[1]; t=float(sys.argv[2]); A=[float(v) for v in sys.argv[3].split(',')]; B=[float(v) for v in sys.argv[4].split(',')]
R,F=load(run); acc,walk=counts(R,F,t)
def dil(mask,rad):
    k=int(np.ceil(rad/0.05)); yy,xx=np.mgrid[-k:k+1,-k:k+1]; ker=((np.hypot(xx,yy)*0.05)<=rad+1e-9).astype(np.uint8)
    return cv2.dilate(mask.astype(np.uint8),ker)>0
for lab_,cw,cm in (('cam',1.0,3),('nocam',0,0)):
    g,org,co,cc=grid(acc,walk,cw,cm)
    wm=np.zeros(g.shape,bool)
    for (i,j) in walk:
        ii,jj=i-int(np.floor(org[0]/SRES)),j-int(np.floor(org[1]/SRES))
        if 0<=jj<g.shape[0] and 0<=ii<g.shape[1]: wm[jj,ii]=True
    ca=(int((A[1]-org[1])/SRES),int((A[0]-org[0])/SRES)); cb=(int((B[1]-org[1])/SRES),int((B[0]-org[0])/SRES))
    for name,r in (('normal',0.13),('tight',0.10),('thin',0.05)):
        blk=(dil(g==1,r+0.025)|dil(g==2,r+0.105))&~wm
        nn,ll=cv2.connectedComponents((~blk).astype(np.uint8),connectivity=8)
        print(lab_,name,'A blocked',bool(blk[ca]),'B blocked',bool(blk[cb]),'connected',ll[ca]==ll[cb] and not blk[ca], 'camclear cells',cc.sum())
