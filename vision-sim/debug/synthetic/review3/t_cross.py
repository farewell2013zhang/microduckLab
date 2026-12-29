# Two same-colour 30x30 boxes cross: target A moves right at V, B moves left at V on a row offset DY. Count frames the
# mask is mostly on B (wrong one) and frames A has no mask. argv: V DY
from h import *
V=int(sys.argv[1]); DY=int(sys.argv[2]); S=30
rng=np.random.default_rng(0)
def frame(ax,bx):
    f=np.full((h,w,3),FLOOR,np.float32); box(f,150+DY,bx,S); box(f,150,ax,S); return noisy(f,rng)
ax,bx=100,520; cm=C.CarriedMask(boxmask(150,ax,S),frame(ax,bx)); onB=noA=n=0
while ax<560 and bx>30:
    ax+=V; bx-=V; r=cm.update(frame(ax,bx),I); n+=1
    a=int((boxmask(150,ax,S)&r).sum()); b=int((boxmask(150+DY,bx,S)&~boxmask(150,ax,S)&r).sum())
    apart=abs(ax-bx)>S+4
    onB+= apart and b>a; noA+= apart and a==0
    if abs(ax-bx)<80: row(n,cm,r,ax=ax,bx=bx,onA=a,onB=b)
print('V',V,'DY',DY,'frames apart with mask mostly on B',onB,'frames apart with no mask on A',noA,'of',n)
