import sys, numpy as np
P=np.load(sys.argv[1])['P']; C=np.load('lm2_pairs.npz')['P']
for T in (2,3):
  for F in (0.8,0.85,0.9):
    tot=[0,0,0,0]; miss={}
    for sd in (8,9):
      has={}
      for r in C[C[:,0]==sd]: has[r[1]]=has.get(r[1],False) or r[3]<1.0
      for q,h in has.items():
        R=P[(P[:,0]==sd)&(P[:,1]==q)&(P[:,4]>=T)&(P[:,4]>=1.5*np.maximum(P[:,5],1))&(P[:,6]>=F)]
        if not len(R):
            if h: tot[3]+=1; miss.setdefault(sd,[]).append(int(q))
            continue
        b=R[np.argmax(R[:,6]+0.02*R[:,4])]
        tot[0 if b[3]<1.0 else 1 if b[3]<1.5 else 2]+=1
    print(f'cam>={T} f>={F}: right {tot[0]}, near {tot[1]}, WRONG {tot[2]}, missed {tot[3]} {miss}')
