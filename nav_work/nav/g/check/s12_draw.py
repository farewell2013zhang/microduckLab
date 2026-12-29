import sys,json,numpy as np,cv2,bisect
sys.path.insert(0,'check'); from recon import load
run='gf_s12L3'; R,F=load(run)
J=[json.loads(l) for l in open(run+'.jsonl') if l.startswith('{"d_odom')]
ts=[r[0] for r in R]
cab=(0.67,1.03,-0.18,0.18)
# camera floor points inside the cabinet (false floor) over time
inside_tot=0; rows=[]
for (t,a) in F:
    i=min(bisect.bisect_left(ts,t),len(R)-1); tr=R[i][1]; c,s=np.cos(tr[2]),np.sin(tr[2])
    n_in=0; n=0
    for ax,ay,bx,by in a:
        for f in np.linspace(0,1,12):
            x,y=ax+f*(bx-ax),ay+f*(by-ay); X,Y=tr[0]+c*x-s*y,tr[1]+s*x+c*y; n+=1
            if cab[0]+0.03<=X<=cab[1]-0.03 and cab[2]+0.03<=Y<=cab[3]-0.03: n_in+=1
    inside_tot+=n_in
    if 85<=t<=112: rows.append((t,n_in,n,len(a)))
print('camera floor sample points >=3 cm inside off_cabinet, whole run:',inside_tot)
for r in rows: print('sim_t %.2f: %d of %d samples inside cabinet, %d segments'%r)
# drawing
x0,x1,y0,y1=0.2,2.0,-0.4,1.0; S=300
W,H=int((x1-x0)*S),int((y1-y0)*S)
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ=T['occ'].astype(bool)
py,px=np.mgrid[0:H,0:W]; X=x0+(px+.5)/S; Y=y1-(py+.5)/S
tj=((Y+3.5)/0.01).astype(int); ti=((X+4.5)/0.01).astype(int)
im=np.full((H,W,3),255,np.uint8); im[occ[tj,ti]]=(110,110,110)
P=lambda x,y:(int((x-x0)*S),int((y1-y)*S))
tx,ty,dg=[float(v) for v in open(run+'.h2w').read().split(',')]; an=np.radians(dg)
Wm=lambda p:(np.cos(an)*p[0]-np.sin(an)*p[1]+tx, np.sin(an)*p[0]+np.cos(an)*p[1]+ty)
# camera floor segments in 103..110 sim (green, thin)
for (t,a) in F:
    if 103<=t<=110:
        i=min(bisect.bisect_left(ts,t),len(R)-1); tr=R[i][1]; c,s=np.cos(tr[2]),np.sin(tr[2])
        for ax,ay,bx,by in a:
            A=(tr[0]+c*ax-s*ay,tr[1]+s*ax+c*ay); B=(tr[0]+c*bx-s*by,tr[1]+s*bx+c*by)
            cv2.line(im,P(*A),P(*B),(120,220,120),1)
tp=[];bp=[];wps=set()
for d in J:
    if 78<=d['t']<=102:
        tp.append(P(*d['truth'][:2]))
        ph=(d['nav'] or {}).get('pose_h')
        if ph: bp.append(P(*Wm(ph)))
        wh=(d['nav'] or {}).get('wp_h')
        if wh and not isinstance(wh[0],list): wps.add(tuple(np.round(Wm(wh),3)))
cv2.polylines(im,[np.array(tp,np.int32)],False,(0,0,0),2)
cv2.polylines(im,[np.array(bp,np.int32)],False,(255,120,0),2)
for q in wps: cv2.circle(im,P(*q),4,(255,0,255),-1)
BX=np.array([[-0.048,-0.071],[0.075,-0.071],[0.075,0.071],[-0.048,0.071]])
for d in J:
    if any(abs(d['t']-te)<0.04 for te in (94.33,94.77,95.29,95.83)):
        tr=d['truth']; c,s=np.cos(tr[2]),np.sin(tr[2])
        pts=np.array([P(tr[0]+c*x-s*y,tr[1]+s*x+c*y) for x,y in BX],np.int32)
        cv2.polylines(im,[pts],True,(0,0,255),2)
        cv2.putText(im,f"{d['t']:.1f}",(pts[1][0]-10,pts[1][1]+18),0,0.4,(0,0,200),1)
for k,txt in enumerate(["gf_s12 t=78-102 s, goal 8 kind try (grid 0.1 m)","black: true path   blue: robot's own pose (via final h2w)","magenta: try route waypoints (via final h2w)","red: body at the 4 contacts (t label)","grey: truth; lower block = off_cabinet","green: camera floor segs, sim_t 103-110"]):
    cv2.putText(im,txt,(5,330+k*14),0,0.38,(0,0,0),1)
for xx in np.arange(0.2,2.01,0.1): cv2.line(im,P(xx,y0),P(xx,y0+0.03),(0,0,0),1)
for yy in np.arange(-0.4,1.01,0.1): cv2.line(im,P(x0,yy),P(x0+0.03,yy),(0,0,0),1)
cv2.imwrite('check/gf_s12_contact.png',im); print('check/gf_s12_contact.png')
