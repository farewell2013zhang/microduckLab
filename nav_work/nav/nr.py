import json,sys,collections
for f in sys.argv[1:]:
    rows=[json.loads(l) for l in open(f) if l.startswith('{"d_odom')]
    tot=len(rows); t0=rows[0]['t']; t1=rows[-1]['t']
    g=collections.defaultdict(lambda:[0,0,None,None,collections.Counter(),0.0])
    for r in rows:
        n=r.get('nav') or {}
        k=r['goal']; G=g[k]; G[0]+=1
        if G[2] is None: G[2]=r['t']
        G[3]=r['t']
        if n.get('planned') is False:
            G[1]+=1; G[4][r['mode'].split()[0]]+=1; G[5]+=abs(r['vx'])+abs(r['vyaw'])
    nr=sum(G[1] for G in g.values())
    print(f"{f}: 总帧 {tot}, {t1-t0:.0f} s, {tot/(t1-t0):.1f} 帧/s, 无路线帧 {nr}")
    for k,G in sorted(g.items()):
        if G[1]: print(f"   目标{k}: 帧 {G[0]} ({G[3]-G[2]:.0f} s), 无路线 {G[1]}, 模式 {dict(G[4])}, 平均|速度| {G[5]/G[1]:.3f}")
