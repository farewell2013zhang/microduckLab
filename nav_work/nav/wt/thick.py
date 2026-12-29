"""thick.py RUN... : how far map obstacles spread into true free space. For every true-free truth cell (truth map res)
within 25 cm of a true obstacle and seen by the map (not unknown), share marked obstacle, by distance to the true
obstacle: 0-5, 5-10, 10-15, 15-20, 20-25 cm. RUN = explore/vnav-twin log (grid via RUN.h2w) or slam_replay out
(grid via rigid fit of node poses to truth), or 'A:MC.jsonl' / 'B:MC.jsonl' (truth-pose / node-anchored, decomp.py)."""
import json, sys, math, numpy as np, cv2
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz'); occ=T['occ'].astype(np.uint8); tr=float(T['res']); tx0=float(T['x0']); ty0=float(T['y0'])
dt=cv2.distanceTransform((1-occ).astype(np.uint8),cv2.DIST_L2,5)*tr
jj,ii=np.where((occ==0)&(dt<0.25)); WX=tx0+(ii+.5)*tr; WY=ty0+(jj+.5)*tr; D=dt[jj,ii]
def load(run):
    b=open(run+'.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
    try:
        hx,hy,hd=map(float,open(run.replace('.jsonl','.h2w')).read().split(',')); a=math.radians(hd); t=np.array([hx,hy])
    except FileNotFoundError:
        J=json.load(open(run+'.slam.json')); ns=[n for n in J['nodes'] if n.get('truth')]
        P=np.array([n['pose'][:2] for n in ns]); Q=np.array([n['truth'][:2] for n in ns]); pc,qc=P.mean(0),Q.mean(0)
        U,S,Vt=np.linalg.svd((P-pc).T@(Q-qc)); Rm=(U@Vt).T; a=math.atan2(Rm[1,0],Rm[0,0]); t=qc-Rm@pc
    c,s=math.cos(a),math.sin(a); mx=c*(WX-t[0])+s*(WY-t[1]); my=-s*(WX-t[0])+c*(WY-t[1])
    mi=np.floor((mx-h['x0'])/h['res']).astype(int); mj=np.floor((my-h['y0'])/h['res']).astype(int)
    ok=(mi>=0)&(mj>=0)&(mi<h['w'])&(mj<h['h']); cell=np.full(WX.shape,3); cell[ok]=g[mj[ok],mi[ok]]
    return cell
def from_counts(M):
    R,X0=0.05,-5.0; ob=(M[1]>=2)&(2*M[1]>=M[0]); seen=(M[0]+M[1])>0
    i=((WX-X0)/R).astype(int); j=((WY-X0)/R).astype(int); cell=np.where(ob[j,i],1,np.where(seen[j,i],0,3)); return cell
for run in (sys.argv[1:] if __name__=="__main__" else []):
    if run[:2] in ('A:','B:'):
        sys.argv=[sys.argv[0],run[2:]]; import importlib, decomp; importlib.reload(decomp)
        cell=from_counts(decomp.A if run[0]=='A' else decomp.Bm)
    else: cell=load(run)
    seen=cell!=3; r=[]
    for lo in range(0,25,5):
        m=seen&(D>=lo/100)&(D<(lo+5)/100); r.append(f'{100*np.mean(cell[m]==1):4.0f}')
    print(f'{run.split("/")[-1]:28s} obstacle % at 0-5/5-10/10-15/15-20/20-25 cm from true wall: '+' '.join(r)+f'   (seen {100*seen.mean():.0f}%)')
