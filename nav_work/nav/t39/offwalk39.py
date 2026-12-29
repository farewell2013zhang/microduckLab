import json,sys,numpy as np,cv2
m=json.load(open(sys.argv[1]));g=m['grid']
W=(np.frombuffer(g['walk'].encode(),np.uint8).reshape(g['h'],g['w'])==ord('1'))
dt=cv2.distanceTransform((~W).astype(np.uint8),cv2.DIST_L2,5)*g['res']
F=np.load(sys.argv[2])['F']
def dd(x,y):
    i=((x-g['x0'])/g['res']).astype(int); j=((y-g['y0'])/g['res']).astype(int); return dt[j,i]
d=dd(F[:,1],F[:,2]); dc=dd(F[:,5],F[:,6]); o=d>0.06
print('body >6cm off',o.sum(),'max',d.max().round(2),'carrot >6cm off',(dc>0.06).sum(),'max',dc.max().round(2),'modes',np.bincount(F[o,4].astype(int),minlength=4))
idx=np.where(o)[0]; print(idx[:40])
for k in idx[:3]: print(k,np.round(F[k],2),round(float(d[k]),2),'lag',round(float(np.hypot(F[k,1]-F[k,5],F[k,2]-F[k,6])),2))
