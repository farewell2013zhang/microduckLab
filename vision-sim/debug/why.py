import sys,json; sys.path.insert(0,'.')
import track_sim as T, tracker as K
sw=[]; orig=K.MotionTracker._maybe_switch
def wrap(self,rgb,obs):
    b=(self.u,self.v); r=orig(self,rgb,obs)
    if (self.u,self.v)!=b and obs.u!=r.u: sw.append((round(b[0]),round(b[1]),round(self.u),round(self.v)))
    return r
K.MotionTracker._maybe_switch=wrap
g=dict(tolerance_px=2,diff_threshold=18,min_area=20)
for n,s in (('circle',1),('approach',0)):
    sw.clear(); x=T.run(n,15,s,False,T.build_model(T.RED),**g)
    print(n,{k:x[k] for k in('lock_starts','wrong_lock_starts','tracked_frames','wrong_frames','locked_pct','drops_to_acquire')},'switches',sw[:8])
    r=[json.loads(l) for l in open(f'runs/{n}_15hz_s{s}.jsonl')]
    print([(a['t'],a['state'],b['state'],a['score']) for a,b in zip(r,r[1:]) if a['state']!=b['state']][:8])
    print('first wrong',[ (q['t'],round(q['bearing_err_deg'],1),q['score']) for q in r if q['bearing_err_deg'] and q['bearing_err_deg']>3][:6])
