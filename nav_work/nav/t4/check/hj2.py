import json,sys,numpy as np
def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
for f in sys.argv[1:]:
    T=[];J=[];C=[];TY=[];VY=[];VX=[]
    for l in open(f):
        r=json.loads(l); fo=r.get('follow')
        if not fo or 'head' not in fo: continue
        T.append(r['sim_t0']); J.append(fo['head']['j']); C.append(fo['head']['cmd']); TY.append(r['truth'][2]); VY.append(r['vyaw']); VX.append(r['vx'])
    T=np.array(T);J=np.array(J);C=np.array(C);TY=np.unwrap(np.array(TY));VY=np.array(VY);VX=np.array(VX)
    yr=np.gradient(TY,T)
    # command shifted by 0.2 s
    Cs=np.interp(T-0.2,T,C)
    e=J-Cs
    still=(np.abs(np.gradient(C,T))<0.05)
    for name,m in [('all',np.ones_like(T,bool)),('cmd const, |yr|<0.2',still&(np.abs(yr)<0.2)),('cmd const,|yr|>0.5',still&(np.abs(yr)>0.5)),('cmd const, walking vx>0.05',still&(VX>0.05)&(np.abs(yr)<0.2))]:
        if m.sum()==0: continue
        print(f.split('/')[-1],name,m.sum(),'|j-cmd(t-0.2)| med %.3f p90 %.3f p99 %.3f'%tuple(np.percentile(np.abs(e[m]),[50,90,99])))
    # sign check: correlation of e with yaw rate
    m=still
    print('  corr(j-cmd, body yaw rate) when cmd const: %.2f; slope %.3f s'%(np.corrcoef(e[m],yr[m])[0,1], np.polyfit(yr[m],e[m],1)[0]))
