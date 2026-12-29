import json,glob,collections
stats=collections.defaultdict(collections.Counter); rows=0
perworld=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
for f in sorted(glob.glob('runs_audit/heldout/*.jsonl')):
    w=f.split('/')[-1].rsplit('_s',1)[0]
    for l in open(f):
        q=json.loads(l)
        if q['state']!='track' or q['bearing_err_deg'] is None: continue
        g=q['ghost_err_deg']; rows+=1
        kind='object' if q['bearing_err_deg']<5 else 'shadow' if g.get('shadow',99)<2.5 else 'reflection' if g.get('mirror',99)<2.5 else 'other'
        for c,v in {tuple(x) for x in q['clues']}:
            stats[(c,v)][kind]+=1; perworld[(c,v)][w][kind]+=1
print('frames',rows)
print('clue'.ljust(42),'n'.rjust(6),'object shadow reflect other')
for (c,v),s in sorted(stats.items()):
    n=sum(s.values()); print(f'{c} = {v}'.ljust(42),str(n).rjust(6),*[f"{100*s[k]/n:6.1f}" for k in ('object','shadow','reflection','other')])
print('where clues that say NOT object fire on real objects')
for key in (('reading_on_floor',True),('lines_run_through',True),('camera_explains_it',True),('darker_copy_of_surroundings',True),('network_sees_something_real',False),('real_size_steady',False)):
    print(key,{w:s['object'] for w,s in perworld[key].items() if s['object']>=5})
