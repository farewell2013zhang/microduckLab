import sys,numpy as np,cv2
# start.py SEED: a start pose "x,y,yaw_deg" on true free floor >= 0.35 m from obstacles and drops (seeded)
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ,drop,r,x0,y0=T['occ'].astype(bool),T['drop'].astype(bool),float(T['res']),float(T['x0']),float(T['y0'])
d=cv2.distanceTransform((~(occ|drop)).astype(np.uint8),cv2.DIST_L2,5)*r
jj,ii=np.where(d>=0.35); X,Y=x0+(ii+.5)*r,y0+(jj+.5)*r; ok=(abs(X)<3.9)&(abs(Y)<2.9)
rng=np.random.default_rng(int(sys.argv[1])); k=rng.choice(np.where(ok)[0])
print(f"{X[k]:.2f},{Y[k]:.2f},{rng.uniform(-180,180):.0f}")
