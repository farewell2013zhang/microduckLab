import sys, json, numpy as np, cv2, mujoco
sys.argv=[sys.argv[0]]+sys.argv[1:]
import camfit as C
seed=int(sys.argv[1]); F=np.load(f'camfit_s{seed}.npy')

CAM=f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
Rr=[json.loads(l) for l in open(f'{C.NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
wall=np.array([r['wall'] for r in Rr]); W=dict(l.split() for l in open(f'{CAM}/index.txt'))
cols=[]
for row in F:
    n='%05d'%int(row[0]); t=Rr[int(np.argmin(abs(wall-float(W[n]))))]['truth']
    a=cv2.imread(f'{CAM}/{n}.jpg'); b=cv2.resize(C.render(t,row[1:7]).astype(np.uint8),(360,640))
    e=cv2.Canny(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),40,100); o=a.copy(); o[e>0]=(0,0,255)
    cols.append(np.vstack([a,o]))
cv2.imwrite(f'fitshow_s{seed}.jpg',cv2.resize(np.hstack(cols),None,fx=0.5,fy=0.5))
