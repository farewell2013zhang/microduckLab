# Thin real targets and corner entry; with and without _trim_thin.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
case=sys.argv[1]; notrim=len(sys.argv)>2
trims=[0,0]
orig=C.CarriedMask._trim_thin
def tt(self,lab):
    a=self.predicted_mask.sum(); 
    if not notrim: orig(self,lab)
    b=self.predicted_mask.sum(); trims[0]+= b<a-5; trims[1]+=max(0,a-b)
C.CarriedMask._trim_thin=tt
rng=np.random.default_rng(2); h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32); G=(40,170,60)
def shape(k):
    m=np.zeros((h,w),bool)
    if case.startswith('pole'):
        W=int(case[4:]); x=200+4*k; m[100:220,x:x+W]=True
    elif case=='handle':            # 40x40 box with a 4 px wide, 30 px long handle on top, moving right
        x=200+5*k; m[140:180,x:x+40]=True; m[110:140,x+18:x+22]=True
    elif case=='corner':            # 50x50 box leaves through the bottom-right corner, comes back in diagonally
        j = k if k<=20 else 40-k
        x=540+6*j; y=270+4*j; m[y:y+50,x:x+50]=True
    elif case=='blackhandle':       # green box with a black 4 px handle (two-coloured object)
        x=200+5*k; m[140:180,x:x+40]=True; m[110:140,x+18:x+22]=True
    elif case=='diag':              # thin diagonal stick 5 px thick, 80 long, moving right
        x0=200+4*k; import cv2; c=np.zeros((h,w),np.uint8); cv2.line(c,(x0,120),(x0+60,200),1,5); m=c>0
    return m
def frame(m):
    f=floor.copy(); f[m]=G
    if case=='blackhandle': f[m & (np.arange(h)[:,None]<140)]=(25,25,25)
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
K=40 if case!='corner' else 41; start=0
if case=='corner':
    # tracked first in view, leaves through corner, comes back
    pass
m0=shape(0); cm=C.CarriedMask(m0,frame(m0)); ious=[]
for k in range(1,K):
    t=shape(k); r=cm.update(frame(t),I)
    iou=(r&t).sum()/max(1,(r|t).sum()); ious.append(iou)
    if iou<0.5 or k%8==0: print(k,int(t.sum()),int(r.sum()),'%.2f'%iou,cm.state,cm.note)
a=np.array(ious); print(case,'notrim' if notrim else 'trim','mean IoU %.2f under0.5 %d trims %d px_cut %d'%(a.mean(),(a<.5).sum(),trims[0],trims[1]))
