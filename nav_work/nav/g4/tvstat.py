import sys, numpy as np
P=np.load(sys.argv[1])['P']; C=np.load('lm2_pairs.npz')['P']
has={}
for r in C: has[(r[0],r[1])]=has.get((r[0],r[1]),False) or r[3]<1.0
for T in (2,3,4):
    for F in (0.7,0.75,0.8,0.85):
        right=near=wrong=0; he=[]; pe=[]
        for (sd,q),h in has.items():
            R=P[(P[:,0]==sd)&(P[:,1]==q)&(P[:,4]>=T)&(P[:,4]>=1.5*np.maximum(P[:,5],1))&(P[:,6]>=F)]
            if not len(R): continue
            b=R[np.argmax(R[:,6]+0.02*R[:,4])]
            if b[3]<1.0: right+=1; he.append(abs(b[7])); pe.append(b[8])
            elif b[3]<1.5: near+=1
            else: wrong+=1
        print(f"cam>={T} ratio 1.5 f>={F}: of {sum(has.values())}: right {right}, near {near}, WRONG {wrong}" + (f" | heading max {max(he):.1f}, pos max {max(pe):.2f}" if he else ''))
