import json,sys,math,numpy as np
import os; H=math.radians(float(os.environ.get("FOLLOW_HALF","13.1"))); w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
b=open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin','rb').read(); nl=b.index(b'\n'); hd=json.loads(b[:nl]); C=np.frombuffer(b[nl+1:],np.uint8).reshape(hd['h'],hd['w'])
def blocked(a,q):
    n=int(max(abs(q[0]-a[0]),abs(q[1]-a[1]))/(hd['res']*0.5))+1
    for k in range(1,n):
        f=k/n; i=int((a[0]+f*(q[0]-a[0])-hd['x0'])/hd['res']); j=int((a[1]+f*(q[1]-a[1])-hd['y0'])/hd['res'])
        if 0<=i<hd['w'] and 0<=j<hd['h'] and C[j,i]: return True
    return False
CATS=['in view','blocked/far','beyond reach','aim wrong (estimate)','aim ok, head/body lag','hold on empty spot']
res={}
for grp in sys.argv[1:]:
    name,fs=grp.split('=',1); fs=fs.split(','); c=dict.fromkeys(CATS,0); n=0
    for f in fs:
        for l in open(f):
            r=json.loads(l); fo=r.get('follow')
            if not fo or fo.get('kind')!='follow' or not fo.get('mover_w'): continue
            n+=1; head=fo.get('head'); hj=head['j'] if head else 0.0; cmd=head['cmd'] if head else 0.0
            bb=fo['brg_t']
            if fo['in_view']: k='in view'
            elif fo['dist_t']>20 or blocked(r['truth'][:2],fo['mover_w']): k='blocked/far'
            elif abs(bb)>(1.40 if head else 0.0)+H and not (not head and fo.get('act','').startswith('Turn')): k='beyond reach'
            else:
                e=fo.get('est'); od=r['odom']
                if e and e.get('hold'):
                    m=fo['mover_w']; tr=r['truth']
                    # target in odom
                    dx,dy=m[0]-tr[0],m[1]-tr[1]; cc,ss=math.cos(tr[2]),math.sin(tr[2]); bx,by=cc*dx+ss*dy,-ss*dx+cc*dy
                    C2,S2=math.cos(od[2]),math.sin(od[2]); tx,ty=od[0]+C2*bx-S2*by,od[1]+S2*bx+C2*by
                    if math.hypot(e['mode'][0]-tx,e['mode'][1]-ty)>0.5: k='hold on empty spot'; c[k]+=1; continue
                aim=fo.get('aim')
                if aim is None and e: aim=math.atan2(e['mode'][1]-od[1],e['mode'][0]-od[0])
                if aim is None or abs(w(aim-(od[2]+bb)))>H: k='aim wrong (estimate)'
                else: k='aim ok, head/body lag'
            c[k]+=1
    res[name]={k:v/n for k,v in c.items()}
    print(name,n,' '.join('%s %.1f%%'%(k,100*v/n) for k,v in c.items()))
json.dump(res,open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7s/budget.json','w'))
