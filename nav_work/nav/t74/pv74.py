"""diag: verdicts of regions on truth. args: SET DBG.pkl g,g,..."""
import sys, pickle, numpy as np, cv2
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0,N+'/t66'); sys.path.insert(0,N+'/t59')
import common61b as C, truth59 as TR, lk51 as LK
D=pickle.load(open(sys.argv[2],'rb')); tag=D[0]['tag']; cl=C.clip_of(sys.argv[1],tag); S=TR.seg(tag); G=[int(x) for x in sys.argv[3].split(',')]
for d in D:
    if d['g'] not in G: continue
    t=LK.truth_half(S,cl.Z,d['g'],C.R4); th=cv2.resize(cv2.dilate(t.astype(np.uint8),np.ones((5,5),np.uint8)),(C.W//2,C.H//2),interpolation=cv2.INTER_AREA)>0
    lab=d['lab']; print('g',d['g'],'rs',d['rs'],'props',[(p['why'],p['area']) for p in d['props']])
    for r in np.unique(lab[th]):
        c=(lab==r).sum(); o=((lab==r)&th).sum()
        if o<3: continue
        print('  r',r,'cnt',c,'ontruth',o,'mov',d['mov'][r],'rho',round(d['rho'][r],2),'law',d['law'].get(int(r)),'V',[(k,v,(round(m[0],1),round(m[1],1)),cs) for k,v,m,cs in d['verd'][r]])
