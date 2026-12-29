import sys; sys.path.insert(0,'check')
from recon import *
run=sys.argv[1]; goals=[int(x) for x in sys.argv[2].split(',')]; box=[float(v) for v in sys.argv[3].split(',')]
R,F=load(run)
gstart={}
for r in R: gstart.setdefault(r[3],r[0])
for gi in goals:
    t=gstart[gi]
    acc,walk=counts(R,F,t)
    for lab_,cw,cm in (('cam1,3',1.0,3),('nocam',0.0,0)):
        g,org,co,cc=grid(acc,walk,cw,cm)
        fr,lab,frm,opn=frontiers(g,org)
        inb=[(round(s,2),round(x,2),round(y,2)) for s,x,y,k in fr if box[0]<=x<=box[1] and box[2]<=y<=box[3]]
        # cells in box
        x0,y0=org; i0=int((box[0]-x0)/SRES); i1=int((box[1]-x0)/SRES); j0=int((box[2]-y0)/SRES); j1=int((box[3]-y0)/SRES)
        sub=g[j0:j1,i0:i1]
        print(f"g{gi} t{t:.1f} {lab_}: box cells floor {np.sum(sub==0)} unk {np.sum(sub==3)} obst {np.sum(sub==1)} open-unk {np.sum(opn[j0:j1,i0:i1])} camonly-floor {np.sum(co[j0:j1,i0:i1])} frontier cells {np.sum(frm[j0:j1,i0:i1])} | groups>=0.3 in box: {inb}")
