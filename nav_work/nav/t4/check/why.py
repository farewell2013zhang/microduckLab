import json,sys,math,numpy as np
H=math.radians(13.1)
w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
def load(f):
    R=[json.loads(l) for l in open(f)]
    return [r for r in R if r.get('follow')]
for f in sys.argv[1:]:
    R=load(f)
    k0=next((i for i,r in enumerate(R) if r['follow'].get('on')),None)
    W=[r for r in R[k0:] if r['follow'].get('kind')=='follow']
    t=np.array([r['sim_t'] for r in R[k0:]])
    c={}
    tot=0
    for i,r in enumerate(W):
        fo=r['follow']; hd=fo.get('head'); j=hd['j'] if hd else 0.0; cmd=hd['cmd'] if hd else 0.0
        b=fo['brg_t']; e=w(b-j)
        if fo['in_view']: k='in_view'
        elif fo['dist_t']<0: k='no mover'
        elif abs(e)<=H: k='blocked/far'
        else:
            reach = 1.40+H if hd else H
            est=fo.get('est')
            # estimate error in bearing: aim vs truth (odometry): truth bearing in odom = odom yaw + brg_t (approx)
            aim=fo.get('aim')
            if aim is None and est:
                aim=math.atan2(est['mode'][1]-r['odom'][1],est['mode'][0]-r['odom'][0])
            tb=r['odom'][2]+b
            if est is None: sub='no est'
            elif abs(w(aim-tb))>H: sub='aim wrong'
            elif hd and abs(w(b-cmd))<=H: sub='aim ok, head lag'
            elif hd: sub='aim ok, cmd clamped/other'
            else: sub='aim ok, body not turned'
            un=fo.get('unseen',-1)
            us='seen<1s' if 0<=un<1 else 'unseen1-5' if 0<=un<5 else 'unseen>5'
            k=('reach ' if abs(b)<=reach else 'behind ')+sub+' | '+us
        c[k]=c.get(k,0)+1; tot+=1
    print('==',f.split('/')[-1],'follow frames',tot)
    for k,v in sorted(c.items(),key=lambda x:-x[1]):
        if v/tot>0.01: print('   %5.1f%%  %s'%(100*v/tot,k))
