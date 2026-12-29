"""Why does the near box (s218 f6262-6292) look skewed? Project truth box corners with the truth camera; compare to image."""
import sys, json, numpy as np, cv2
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0,f'{N}/seg44'); import render44 as R4
tag='t42v_l_s218'; OUT=f'{N}/t51/persp'
K=np.array([[434.55844123,0,179.5],[0,434.55844123,319.5],[0,0,1]])
Z=np.load(f'{N}/diag45/out/{tag}.pose45.npz'); T=Z['sim_t']; Rt=Z['Rt']; Ct=Z['Ct']
mv=json.load(open(f'{N}/t34/mover_l_s218.json')); mt,mx,my,myaw=R4.mover_track(tag)
def eul(R):  # camera axes in world: forward=z, right=x, down=y
    f=R[:,2]; r=R[:,0]; yaw=np.degrees(np.arctan2(f[1],f[0])); pitch=np.degrees(np.arcsin(-f[2]))
    roll=np.degrees(np.arctan2(-r[2], np.hypot(r[0],r[1]))); return yaw,pitch,roll
tiles=[]; f0=6262
print('f t | cam yaw pitch roll | cam pos (mm, rel f0) height | box x y yaw | dist face | top-edge ang pred | bottom ang pred | right ang pred')
for f in range(6262,6294,3):
    x,y,yw=[np.interp(T[f],mt,a) for a in (mx,my,myaw)]
    P=R4.corners(x,y,yw,mv['size']); dc=(P-Ct[f])@Rt[f]
    uv=(dc[:,:2]/np.maximum(dc[:,2:3],1e-3))*K[0,0]+K[:2,2]
    zc=P[:,2]; top=zc>zc.mean()
    # face nearest camera: 4 corners with smallest depth
    near=np.argsort(dc[:,2])[:4]
    nt=[i for i in near if top[i]]; nb=[i for i in near if not top[i]]
    def ang(a,b): d=uv[b]-uv[a]; return np.degrees(np.arctan2(d[1],d[0]))
    at=ang(*nt) if len(nt)==2 else np.nan; ab=ang(*nb) if len(nb)==2 else np.nan
    # right vertical edge: the near-face corner pair with the larger u
    pr=sorted(near,key=lambda i:uv[i,0])[-2:]; ar=ang(*pr)
    yawc,pit,rol=eul(Rt[f]); dp=(Ct[f]-Ct[f0])*1000
    print(f"{f} {T[f]:.2f} | {yawc:6.1f} {pit:5.1f} {rol:5.1f} | {dp[0]:5.0f} {dp[1]:5.0f} {dp[2]:5.0f} h={Ct[f][2]:.3f} | {x:.3f} {y:.3f} {np.degrees(yw):6.1f} | {dc[near,2].min():.3f} | {at:6.1f} | {ab:6.1f} | {ar:6.1f}")
    im=cv2.imread(f'{N}/t34/runs/{tag}_frames/{f:06d}.jpg')
    for a,b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
        if dc[a,2]>0.02 and dc[b,2]>0.02: cv2.line(im,tuple(map(int,uv[a])),tuple(map(int,uv[b])),(255,0,255),1)
    for i in range(8):
        if dc[i,2]>0.02: cv2.circle(im,tuple(map(int,uv[i])),4,(0,255,255) if top[i] else (255,255,0),-1)
    cv2.putText(im,f'{f} {T[f]:.2f}',(5,20),0,0.6,(255,255,255),2)
    tiles.append(cv2.resize(im,(180,320)))
row=lambda a:np.hstack(a); g=np.vstack([row(tiles[:6]),row(tiles[6:12])]) if len(tiles)>=12 else row(tiles)
cv2.imwrite(f'{OUT}/persp51_grid.png',g); print('corner order check', R4.corners(0,0,0,mv['size']).round(3).tolist())
