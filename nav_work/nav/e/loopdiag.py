import json,sys,math
def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi
def comp(a,d):
    c,s=math.cos(a[2]),math.sin(a[2]); return [a[0]+c*d[0]-s*d[1],a[1]+s*d[0]+c*d[1],wrap(a[2]+d[2])]
def rel(a,b):
    c,s=math.cos(a[2]),math.sin(a[2]); dx,dy=b[0]-a[0],b[1]-a[1]; return [c*dx+s*dy,-s*dx+c*dy,wrap(b[2]-a[2])]
for f in sys.argv[1:]:
    d=json.load(open(f)); N=d['nodes']; M=d['matches']
    nl=sum(e['loop'] for e in d['edges'])
    print(f"== {f.split('/')[-1]}  nodes {len(N)} matches {len(M)} loop edges kept {nl}")
    cnt={}
    for m in M:
        c,n=m['node'],m['near']
        tc,tn=N[c]['truth'],N[n]['truth']
        corr=comp(m['near_pose'],rel(tn,tc))
        need=[corr[0]-m['pose_before'][0],corr[1]-m['pose_before'][1],wrap(corr[2]-m['pose_before'][2])]
        got=m['shift']
        err=math.hypot(got[0]-need[0],got[1]-need[1]); eth=math.degrees(abs(wrap(got[2]-need[2])))
        inwin=abs(need[0])<=0.5 and abs(need[1])<=0.5 and abs(math.degrees(need[2]))<=20
        tdist=math.hypot(tc[0]-tn[0],tc[1]-tn[1])
        if m['pts']<30: why='few_pts'
        elif m['accepted']: why='ACC_ok' if err<0.10 and eth<4 else 'ACC_WRONG'
        else:
            ed=abs(got[0])>=0.5-1e-6 or abs(got[1])>=0.5-1e-6 or abs(math.degrees(got[2]))>=20-1e-6
            if m['best']<0.45: why='low_score'
            elif m['best']-m['second']<0.12: why='ambiguous'
            elif ed: why='on_edge'
            else: why='?'
        tag=why+('' if inwin else '+OUTWIN')
        cnt[tag]=cnt.get(tag,0)+1
        print(f" n{c:3d}->{n:3d} truedist {tdist:.2f} need ({need[0]:+.2f},{need[1]:+.2f},{math.degrees(need[2]):+5.1f}) got ({got[0]:+.2f},{got[1]:+.2f},{math.degrees(got[2]):+5.1f}) best {m['best']:.2f} 2nd {m['second']:.2f} pts {m['pts']} {tag}")
    print(' summary',cnt)
    # missed opportunities: node c, older node j (j<=c-3) true dist<1.5 but no match logged for c
    done={m['node'] for m in M}
    miss=0
    for c in range(4,len(N)):
        js=[j for j in range(0,c-2) if math.hypot(N[c]['truth'][0]-N[j]['truth'][0],N[c]['truth'][1]-N[j]['truth'][1])<1.5]
        if js and (c-1) not in done and c not in done: miss+=1
    # heading error of final pose vs truth (relative to node 0)
    he=[]
    for k,nd in enumerate(N):
        r=rel(N[0]['truth'],nd['truth']); e=rel(N[0]['pose'],nd['pose']); he.append(abs(math.degrees(wrap(r[2]-e[2]))))
    eo=[abs(math.degrees(wrap(rel(N[0]['truth'],nd['truth'])[2]-rel(N[0]['odom'],nd['odom'])[2]))) for nd in N]
    print(f" truly-near nodes with no match: {miss};  final heading err mean {sum(he)/len(he):.1f} max {max(he):.1f};  raw odom heading err mean {sum(eo)/len(eo):.1f} max {max(eo):.1f}")
