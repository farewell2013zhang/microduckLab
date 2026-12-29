import numpy as np
TAGS=[f'{a}_l_s{s}' for a in ('t9b','t9f1','t9f2','t9f12') for s in (37,39,42)]
C=[]
for tag in TAGS:
    f=np.load(f't28/sc/frames_{tag}_rp_c3c_v19.npz'); vis,on=f['vis'].astype(bool),f['on'].astype(bool); n=len(vis)
    sp=np.load(f't19/truth/{tag}.truth19.npz')['speed'][:n]; st=sp<=0.1
    i=1
    while i<n:
        if st[i] and not st[i-1]:
            s=i; j=i
            while j<n and st[j] and j-s<45: j+=1
            a=max(0,s-45); seenmv=(vis[a:s]&~st[a:s]).sum()
            lost=(vis[s:j]&~on[s:j]).sum()
            if seenmv>=10: C.append((int(lost),tag,s,int(seenmv),int(on[a:s].sum())))
            i=j
        else: i+=1
C.sort(reverse=True); used=set()
for L,tag,s,sm,onb in C:
    if tag in used: continue
    used.add(tag); print(tag,s,'lost',L,'seen-moving frames',sm,'locked-on-target before stop',onb)
    if len(used)==4: break
