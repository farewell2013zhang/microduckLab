import sys,json; sys.path.insert(0,'.')
import numpy as np,cv2,heldout as H,track_sim as T,tracker as K
frames=[];cur={'f':0,'c':[]};snap={}
sc0=K.MotionTracker._score
def sc(self,seen,away,reach,clipped):
    likes=[K.likeness(seen,k,clipped) for k in (self.first_look,self.recent_look)]
    c,s,z=(max(v) for v in zip(*likes)); n=float(np.exp(-((away/max(reach*.6,1))**2)))
    r=sc0(self,seen,away,reach,clipped); cur['c'].append((round(r,2),round(c,2),round(s,2),round(z,2),round(n,2),int(seen.area),int(away)))
    return r
K.MotionTracker._score=sc
up0=K.MotionTracker.update
def up(self,rgb,*a,**k):
    cur['c']=[]; was=self.tracking; area=self.recent_look.area if self.recent_look else 0; rec=self.recent_look; fst=self.first_look
    r=up0(self,rgb,*a,**k)
    frames.append(dict(f=len(frames),state=r.state,u=r.u,score=round(r.score,2),miss=self.misses,area=round(area),cands=sorted(cur['c'],reverse=True)[:3],was=was,drops=dict(self.drops),chroma=None if rec is None else rec.chroma.round(0).tolist(),first=None if fst is None else fst.chroma.round(0).tolist(),L=None if rec is None else round(rec.lightness)))
    return r
K.MotionTracker.update=up; T.MotionTracker.update=up
r=H.run_world('pulsing_light_wood',300,False)
print({k:r[k] for k in('locked_pct','well_outlined_pct','wrong_frames','drops')})
ms=[f for f in frames if f['was'] and (f['u'] is None or f['state']=='acquire')]
print('first problem frames',[m['f'] for m in ms][:30])
for f in ms[:6]+ms[len(ms)//2:len(ms)//2+3]:
    print(round(f['f']/15,2),f['state'],'miss',f['miss'],'area',f['area'],'cands(score,col,shape,size,near,area,away)',f['cands'],'rec',f['chroma'],'L',f['L'],'first',f['first'])
print('last ok',[ (round(f['f']/15,2),f['score'],f['cands'][:1]) for f in frames if f['u'] is not None][-3:])
print('drops',frames[-1]['drops'])
