import json,sys,numpy as np
for f in sys.argv[1:]:
    t=[];us=[]
    for l in open(f):
        r=json.loads(l); t.append(r['sim_t0']); us.append(r.get('us',0))
    d=np.diff(t); print('%-10s loop dt med %.3f p90 %.3f p99 %.3f max %.2f s; vnav us med %.0f p99 %.0f'%(f.split('/')[-1][:9],np.median(d),np.percentile(d,90),np.percentile(d,99),d.max(),np.median(us),np.percentile(us,99)))
