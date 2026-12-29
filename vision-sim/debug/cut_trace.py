import sys; sys.path.insert(0,'.')
import numpy as np,cv2,track_sim as T,tracker as K
inst={}
oh=T.Head.__init__
def hi(self,m,d): oh(self,m,d); inst['h']=self; inst['d']=d
T.Head.__init__=hi
rows=[];cuts=[]
seg0=K.MotionTracker._segment
def seg(self,rgb,u,v,vel):
    orig=self.motion_marks; got={}
    def spy(x0,y0,x1,y1,w):
        r=orig(x0,y0,x1,y1,w); got['m']=None if r is None else (r[0].copy(),r[1],(x0,y0,x1,y1)); return r
    self.motion_marks=spy if orig else None
    res=seg0(self,rgb,u,v,vel); self.motion_marks=orig
    got['res']=res; got['rgb']=rgb.copy(); got['uv']=(u,v); got['vel']=np.array(vel).copy(); got['f']=len(rows); cuts.append(got); return res
K.MotionTracker._segment=seg
up0=K.MotionTracker.update
def truth(shape):
    h,d=inst['h'],inst['d']; p=d.mocap_pos[1].copy(); u,v,vis=h.project(p); r=0.035*h.K[0,0]/np.linalg.norm(p-d.cam_xpos[h.cam]); t=np.zeros(shape,np.uint8)
    if vis or (-200<u<840 and -200<v<560): cv2.circle(t,(int(u),int(v)),int(r),1,-1)
    return t>0,(u,v,r)
def up(self,rgb,*a,**k):
    was=self.tracking; r=up0(self,rgb,*a,**k); t,tp=truth(rgb.shape[:2])
    row=dict(f=len(rows),state=r.state,phase='-')
    if self.object_mask is not None and r.u is not None and r.state=='track':
        m=self.object_mask>0; row.update(phase='start' if (not was) else 'follow',area=int(m.sum()),truth=int(t.sum()),extra=round(float((m&~t).sum()/max(1,m.sum())),2),cover=round(float((m&t).sum()/max(1,t.sum())),2),rgb=rgb.copy(),m=m.copy(),tp=tp)
    rows.append(row); return r
K.MotionTracker.update=up; T.MotionTracker.update=up
name,seed=sys.argv[1],int(sys.argv[2])
x=T.run(name,15,seed,False,T.build_model(T.TARGET_RGBA.get(name,T.RED)),v2=True)
v=[r for r in rows if 'extra' in r]
mixed=[r for r in v if 0.15<r['extra']<0.9 and r['cover']>0.2]
wrong=[r for r in v if r['cover']<=0.2]
print(name,seed,'lock',x['locked_pct'],'frames',len(v),'| clean',sum(r['extra']<=.15 and r['cover']>.5 for r in v),'mixed(part obj+part bg)',len(mixed),'wrong(not on obj)',len(wrong),'| partial obj only',sum(r['extra']<=.15 and .2<r['cover']<=.5 for r in v))
print('mixed by phase',{p:sum(r['phase']==p for r in mixed) for p in('start','follow')})
print('starts',[(round(r['f']/15,2),r['area'],r['truth'],r['extra'],r['cover']) for r in v if r['phase']=='start'])
print('mixed sample',[(round(r['f']/15,2),r['area'],r['truth'],r['extra'],r['cover']) for r in mixed[::max(1,len(mixed)//10)]])
print('segment calls',len(cuts),'failed',sum(c['res'] is None for c in cuts))
col={cv2.GC_BGD:(0,0,0),cv2.GC_PR_BGD:(90,90,90),cv2.GC_PR_FGD:(0,255,255),cv2.GC_FGD:(0,0,255)}
panels=[]
for c in [c for c in cuts if c['res'] is not None and c.get('m')][:4]:
    x0,y0,x1,y1=c['m'][2]; crop=cv2.cvtColor(c['rgb'][y0:y1,x0:x1],cv2.COLOR_RGB2BGR); mk=np.zeros_like(crop)
    for k,v_ in col.items(): mk[c['m'][0]==k]=v_
    mask,(a,b)=c['res']; o=crop.copy(); o[mask[:y1-y0,:x1-x0]>0]=(0,255,0)
    panels.append(cv2.resize(cv2.vconcat([crop,mk,o]),None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST))
if panels:
    hh=max(p.shape[0] for p in panels); cv2.imwrite(f'debug/cut_{name}.png',cv2.hconcat([cv2.copyMakeBorder(p,0,hh-p.shape[0],0,6,cv2.BORDER_CONSTANT) for p in panels]))
bad=[r for r in v if r['extra']>0.35]
print('frames with >35% not object',len(bad),[(round(r['f']/15,2),r['phase'],r['area'],r['truth'],r['extra'],r['cover']) for r in bad][:24])
sh=[]
for r in bad[:: max(1,len(bad)//5)][:5]:
    o=cv2.cvtColor(r['rgb'],cv2.COLOR_RGB2BGR); o[r['m']]=(0.5*o[r['m']]+0.5*np.array([0,255,0])).astype(np.uint8); u,v_,rr=r['tp']; cv2.circle(o,(int(u),int(v_)),int(rr),(255,255,255),1); o=cv2.rotate(o,cv2.ROTATE_90_CLOCKWISE); cv2.putText(o,f"t={r['f']/15:.1f} {r['phase']} extra={r['extra']} cov={r['cover']}",(4,18),0,.42,(255,255,255),1); sh.append(o)
if sh: cv2.imwrite(f'debug/mixed_{name}.png',cv2.hconcat(sh))
