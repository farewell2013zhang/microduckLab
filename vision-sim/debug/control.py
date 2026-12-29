import sys,json; sys.path.insert(0,'.')
import track_sim as T
for label,g in (('switch OFF',dict(switch_cooldown=10**9)),('switch ON',{})):
  for n,s in (('circle',0),('fast',2),('approach',1),('crossing',0)):
    x=T.run(n,15,s,False,T.build_model(T.RED),**g)
    r=[json.loads(l) for l in open(f'runs/{n}_15hz_s{s}.jsonl')]
    tr=[q for q in r if q['state']=='track' and q['bearing_err_deg'] is not None]
    wrong=[q for q in tr if q['bearing_err_deg']>5]
    near=lambda k:sum(q['ghost_err_deg'][k]<3 for q in wrong)
    ev=[(a['t'],b['state'],None if b['bearing_err_deg'] is None else round(b['bearing_err_deg'],1)) for a,b in zip(r,r[1:]) if a['state']!=b['state']]
    firstwrong=next((q['t'] for q in wrong),None)
    print(label,n,s,'lock%',x['locked_pct'],'starts',x['lock_starts'],'wrong',len(wrong),'/',len(tr),'on mirror',near('mirror'),'on shadow',near('shadow'),'firstwrong',firstwrong,'invis',sum(not q['visible'] for q in wrong),ev[:5],flush=True)
