import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,gen_concepts as C,gen_data as G
from track_sim import Head
rng=np.random.default_rng(20); m=C.build(rng); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=Head(m,d)
names=[*(f"target{i}" for i in range(2)),*(f"clutter{i}" for i in range(8))]; gid={n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n) for n in names}
G.randomise(m,rng,gid); d.mocap_pos[0]=(1,0.1,.1); d.mocap_pos[1]=(6,0,.2); m.light_diffuse[:]=.7; mujoco.mj_forward(m,d)
p=mujoco.Renderer(m,height=360,width=640)
a=C.render_with(p,d,h.cam,False,False); b=C.render_with(p,d,h.cam,True,False); c=C.render_with(p,d,h.cam,True,True)
sh=(a-b).max(axis=2); print('shadow diff percentiles',np.percentile(sh,[1,10,50,90,99,99.9]).round(1),'floor mean a',a[300:].mean().round(1),'b',b[300:].mean().round(1))
print('nlight',m.nlight,'castshadow',m.light_castshadow,'type',m.light_type,'dir',m.light_dir)
ratio=(a-b).max(axis=2)/np.maximum(a.max(axis=2),1)
print('ratio pct',np.percentile(ratio,[50,90,99,99.9]).round(3))
im=cv2.hconcat([cv2.rotate(np.clip(q,0,255).astype(np.uint8),cv2.ROTATE_90_CLOCKWISE) for q in (a,b,np.dstack([np.clip(sh*5,0,255)]*3))]); cv2.imwrite('debug/shade.png',im)
