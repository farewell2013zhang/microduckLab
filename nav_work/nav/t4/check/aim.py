import json,sys,numpy as np
def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
H=np.radians(13.1)
tot={}
for f in sys.argv[1:]:
    rows=[]
    for l in open(f):
        r=json.loads(l); fo=r.get('follow')
        if not fo or 'head' not in fo: continue
        rows.append((r['sim_t0'],fo['head']['j'],fo['head']['cmd'],fo['brg_t'],fo['in_view'],fo['locked'],fo['on'],fo.get('act'),fo['obs'] is not None, fo.get('aim'), r['odom'][2], fo['dist_t']))
    T,J,C,B,IV,LK,ON,ACT,OB,AIM,OY,D=zip(*rows)
    T=np.array(T);J=np.array(J);C=np.array(C);B=np.array(B);IV=np.array(IV);LK=np.array(LK);ON=np.array(ON);OB=np.array(OB)
    e=wrap(B-J)
    m=LK&IV
    # sign check: among in_view frames with |j|>0.3, err small?
    mm=IV&(np.abs(J)>0.3)
    print(f.split('/')[-1],'in_view & |j|>0.3: n=%d  max|brg-j| %.3f  ; with flipped sign would be |brg+j| med %.2f'%(mm.sum(), np.abs(e[mm]).max() if mm.sum() else -1, np.median(np.abs(wrap(B[mm]+J[mm]))) if mm.sum() else -1))
    # aim error when locked (target located by tracker), incl. not in view
    lk=LK
    a=np.abs(e[lk])
    print('   locked frames %d: |brg_t - head| med %.3f p90 %.3f rad (half view %.3f); in view %.1f%%'%(lk.sum(),np.median(a),np.percentile(a,90),H,100*IV[lk].mean()))
    on=ON
    a=np.abs(e[on])
    print('   on frames %d: |brg_t-head| med %.3f p90 %.3f; in view %.1f%%; |brg_t|<=1.40+H: %.1f%%'%(on.sum(),np.median(a),np.percentile(a,90),100*IV[on].mean(),100*np.mean(np.abs(B[on])<=1.4+H)))
    # cmd error vs truth: wrap(brg_t - cmd)
    a=np.abs(wrap(B-C))[lk]
    print('   locked: |brg_t - cmd| med %.3f p90 %.3f'%(np.median(a),np.percentile(a,90)))
