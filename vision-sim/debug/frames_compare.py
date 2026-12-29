import json,glob,os,collections,sys
def kind(q,first):
    if q['t']<first: return 'before first lock'
    if q['state']!='track' or q['u'] is None: return 'no target, in view' if q['visible'] else 'no target, out of view'
    if q['mask_extra'] is None: return 'tracked, no outline'
    if q['mask_extra']>.5 and q['bearing_err_deg'] and q['bearing_err_deg']>5 and (q['mask_cover'] or 0)>.05: return 'object inside a huge outline'
    if q['mask_extra']>.5 and (q['mask_cover'] or 0)<=.05 and q['bearing_err_deg'] and q['bearing_err_deg']>5:
        g=q['ghost_err_deg']; return 'on shadow' if g.get('shadow',99)<2.5 else 'on reflection' if g.get('mirror',99)<2.5 else 'wrong place'
    if q['bearing_err_deg'] and q['bearing_err_deg']>5:
        g=q['ghost_err_deg']; return 'on shadow' if g.get('shadow',99)<2.5 else 'on reflection' if g.get('mirror',99)<2.5 else 'wrong place'
    if q['mask_extra']>.35: return 'background added'
    if (q['mask_cover'] or 0)<.6: return 'part of object'
    return 'good'
def load(d):
    out={}
    for f in sorted(glob.glob(d+'/*.jsonl')):
        r=[json.loads(l) for l in open(f)]; first=next((q['t'] for q in r if q['state']=='track'),12)
        out[os.path.basename(f)[:-6]]=[kind(q,first) for q in r]
    return out
A=load(sys.argv[1]);B=load(sys.argv[2])
ca=collections.Counter(k for v in A.values() for k in v); cb=collections.Counter(k for v in B.values() for k in v); n=sum(ca.values())
for k in sorted(set(ca)|set(cb),key=lambda k:-ca[k]): print(f'{k:26}{100*ca[k]/n:6.1f} ->{100*cb[k]/n:6.1f}')
print('runs: good frames',)
for name in A:
    a,b=A[name].count('good'),B[name].count('good')
    if abs(a-b)>=15: print(' ',name.ljust(26),a,'->',b,'of',len(A[name]))
