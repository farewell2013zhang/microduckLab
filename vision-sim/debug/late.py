import sys,json; sys.path.insert(0,'.')
import numpy as np,track_sim as T,tracker as K,gaze as G
log=[];st={}
gstep=G.GazeScheduler.step
def gs(self,*a): r=gstep(self,*a); st['phase']=self.phase.value; st['off']=tuple(np.round(self.offset,2)); return r
G.GazeScheduler.step=gs
up0=K.MotionTracker.update
def up(self,rgb,R,detect=True,H=None,blobs=None):
    r=up0(self,rgb,R,detect=detect,H=H,blobs=blobs)
    conf=self._confirmed()
    log.append(dict(f=len(log),detect=detect,phase=st.get('phase'),off=st.get('off'),blobs=len(self.blobs),cands=len(self.candidates),conf=len(conf),best=max([(c.hits,round(c.net,1),round(c.path,1)) for c in self.candidates],default=None),state=r.state))
    return r
K.MotionTracker.update=up; T.MotionTracker.update=up
st0=K.MotionTracker._start
fails=[]
def ss(self,rgb,u,v,vel=None):
    r=st0(self,rgb,u,v,vel); fails.append((len(log),round(u),round(v),r.state)); return r
K.MotionTracker._start=ss
x=T.run('approach',15,1,False,T.build_model(T.RED),v2=True)
r=[json.loads(l) for l in open('runs/approach_15hz_s1_v2.jsonl')]
print('first lock',x['acquired_s'],'drops',x['drops'])
for i in range(0,80,6):
    print(round(i/15,2),'vis',r[i]['visible'],'q',r[i]['head_q'],log[i]['phase'],'det',log[i]['detect'],'blobs',log[i]['blobs'],'cand',log[i]['cands'],'conf',log[i]['conf'],'best',log[i]['best'],r[i]['state'])
print('start attempts',fails[:25])
print('detect frames before lock', sum(l['detect'] for l in log[:73]),'with visible',sum(l['detect'] and q['visible'] for l,q in zip(log[:73],r)))
