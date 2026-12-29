import sys; sys.path.insert(0,'check')
from recon import *
run='gf_s12L3'; R,F=load(run)
t=float(sys.argv[1])
acc,walk=counts(R,F,t)
x0w,x1w,y0w,y1w=0.3,1.3,-0.25,0.85
ch={0:'.',1:'#',2:'D',3:' ',5:'s'}
gs={}
for lab_,cw,cm in (('cam',1.0,3),('nocam',0,0)):
    g,org,co,cc=grid(acc,walk,cw,cm); gs[lab_]=(g,org,co,cc)
g,org,co,cc=gs['cam']; g0=gs['nocam'][0]
print(f"recon at sim_t<={t}; rows y from {y1w} down to {y0w}, cols x {x0w}..{x1w}; 5 cm cells. legend . floor # obst D drop ' ' unknown s small; C = obstacle in nocam but FLOOR with cam (cam cleared); c = cam-only floor; X marks true off_cabinet cells")
for y in np.arange(y1w,y0w,-0.05):
    j=int(np.floor((y-org[1])/SRES)); row=''
    for x in np.arange(x0w,x1w,0.05):
        i=int(np.floor((x-org[0])/SRES))
        v=g[j,i]; s=ch.get(v,'?')
        if cc[j,i]: s='C'
        elif co[j,i]: s='c'
        cab=0.67<=x+0.025<=1.03 and -0.18<=y-0.025<=0.18
        row+=s+('X' if cab else ' ')
    print(f"{y:5.2f} |{row}|")
# counts for the cabinet cells
for (i,j),c in sorted(acc.items()):
    x=(i+.5)*SRES; y=(j+.5)*SRES
    if 0.6<=x<=1.05 and 0.1<=y<=0.3: print('cell',round(x,3),round(y,3),'floor,obst,drop,cam =',c)
