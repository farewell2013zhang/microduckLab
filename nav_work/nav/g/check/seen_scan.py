import sys; sys.path.insert(0,'check')
from recon import *
run=sys.argv[1]; gi=int(sys.argv[2]); tgt=[float(v) for v in sys.argv[3].split(',')]; cen=[float(v) for v in sys.argv[4].split(',')]
R,F=load(run)
ts=[r[0] for r in R if r[3]==gi]; t0,t1=ts[0],ts[-1]
for t in np.arange(t0,t1+0.01,max((t1-t0)/12,0.5)):
    out=[]
    for cw,cm in ((1.0,3),(0.0,0)):
        acc,walk=counts(R,F,t); g,org,co,cc=grid(acc,walk,cw,cm); fr,lab,frm,opn=frontiers(g,org)
        # groups having any cell within 0.6 of target, or centroid within 0.6 of tgt/cen
        hit=[]
        for s,x,y,k in fr:
            jj,ii=np.where(lab==k); X=org[0]+(ii+.5)*SRES; Y=org[1]+(jj+.5)*SRES
            dmin=np.min(np.hypot(X-tgt[0],Y-tgt[1]))
            if dmin<0.6 or np.hypot(x-cen[0],y-cen[1])<0.6 or np.hypot(x-tgt[0],y-tgt[1])<0.6: hit.append((round(s,2),round(x,2),round(y,2),round(dmin,2)))
        out.append(hit)
    tr=[r[1] for r in R if r[0]>=t][0]
    print(f"t{t:.1f} truth({tr[0]:.2f},{tr[1]:.2f}) cam:{out[0]}  nocam:{out[1]}")
