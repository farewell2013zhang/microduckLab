import sys; sys.path.insert(0,'check')
from recon import *
exec(open('check/reach.py').read().split("ca,cb=cell(A),cell(B)")[0].replace("A=[float(v) for v in sys.argv[2].split(',')]; B=[float(v) for v in sys.argv[3].split(',')]",""))
R0=[float(v) for v in sys.argv[2].split(',')]
fr,labf,frm,opn=frontiers(G,(h['x0'],h['y0']))
W=lambda x,y:(c*x-s*y+tx,s*x+c*y+ty)
def dil(mask,rad):
    k=int(np.ceil(rad/0.05)); yy,xx=np.mgrid[-k:k+1,-k:k+1]; ker=((np.hypot(xx,yy)*0.05)<=rad+1e-9).astype(np.uint8)
    return cv2.dilate(mask.astype(np.uint8),ker)>0
rc=cell(R0)
for name,r in (('normal',0.13),('tight',0.10)):
    blk=(dil(G==1,r+0.025)|dil(G==2,r+0.105))&~wm
    nn,ll=cv2.connectedComponents((~blk).astype(np.uint8),connectivity=8)
    reach=ll==ll[rc]
    near=dil(reach,0.6)
    for size,x,y,k in fr:
        m=labf==k
        st='in-group' if (m&reach).any() else ('within0.6' if (m&near).any() else 'UNREACHABLE')
        print(name,f"group {size:.2f} world({W(x,y)[0]:.2f},{W(x,y)[1]:.2f})",st)
lk=[float(v) for v in sys.argv[3].split(',')] if len(sys.argv)>3 else None
if lk:
    X,Y=lk; jj=int((Y-h['y0'])/0.05); ii=int((X-h['x0'])/0.05)
    for name,r in (('normal',0.13),('tight',0.10),('thin',0.05)):
        blk=(dil(G==1,r+0.025)|dil(G==2,r+0.105))&~wm
        print('look_at map',lk,'world',[round(v,2) for v in W(X+0.025,Y+0.025)],name,'blocked',bool(blk[jj,ii]),'code',G[jj,ii],'walked',bool(wm[jj,ii]))
