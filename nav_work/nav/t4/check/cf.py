import json,sys,math,numpy as np
H=math.radians(13.1); w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
b=open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin','rb').read(); nl=b.index(b'\n'); hd=json.loads(b[:nl]); C=np.frombuffer(b[nl+1:],np.uint8).reshape(hd['h'],hd['w'])
def blocked(a,q):
    n=int(max(abs(q[0]-a[0]),abs(q[1]-a[1]))/(hd['res']*0.5))+1
    for k in range(1,n):
        f=k/n; i=int((a[0]+f*(q[0]-a[0])-hd['x0'])/hd['res']); j=int((a[1]+f*(q[1]-a[1])-hd['y0'])/hd['res'])
        if 0<=i<hd['w'] and 0<=j<hd['h'] and C[j,i]: return True
    return False
n=0; act=0; ideal=0; unbl=0; unbl_reach=0
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l); fo=r.get('follow')
        if not fo or fo.get('kind')!='follow' or not fo.get('mover_w') or not fo.get('head'): continue
        n+=1; act+=fo['in_view']
        bl=blocked(r['truth'][:2],fo['mover_w'])
        ok=not bl and fo['dist_t']<=20
        unbl+=ok; unbl_reach+=ok and abs(fo['brg_t'])<=1.4+H
        ideal+= ok and abs(w(fo['brg_t']-fo['head']['cmd']))<=H
print('follow frames %d: actual in view %.1f%%, if head == cmd %.1f%%, unblocked %.1f%%, unblocked & within head reach %.1f%%'%(n,100*act/n,100*ideal/n,100*unbl/n,100*unbl_reach/n))
