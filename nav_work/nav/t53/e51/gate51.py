"""t51/gate51.py: T47 gate on the 2 user clips with the FROZEN T50 detector (eval51.FROZEN) -> res/clips51.md + videos draw/vid51_*.mp4.
Drawing via lk51.draw_panel (magenta outline+hatch = detected, green = truth, cyan = false-pixel blob; never red: red rug), videos via lk51.video.
Leak scorer: lk51.leak_blobs per frame (false pixels outside truth dilated 3 half px, blobs >= 30 half px)."""
import sys, os, time
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); os.chdir('/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, seg51 as SG, render44 as R4, core51 as C, eval51 as E, lk51 as LK
tag='t42v_l_s218'; clip=M.Clip(tag); T=clip.T; Z=clip.Z; S=dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
K9=np.ones((9,9),np.uint8); K17=np.ones((17,17),np.uint8); D='draw'; L=[]
t_all=time.time(); nfr=0
for name,a,b in [('t170-174',170.0,174.0),('t450-454',450.0,454.5)]:
    fr=[f for f in range(len(T)) if a-0.01<=T[f]<=b+0.01]; nfr+=len(fr)
    res,B=SG.run(clip,fr,None,log=lambda s: L.append('    '+s))
    rows=[]; frames=[]
    for f in fr:
        tmh=LK.truth_half(S,Z,f,R4)
        d8=cv2.dilate(tmh.astype(np.uint8),K9)>0; d16=cv2.dilate(tmh.astype(np.uint8),K17)>0
        regs=[o['track'][f] for o in res.values() if f in o['track'] and o['start']<=f<=o['end']]
        sp=float(Z['tspeed'][f]); npx=int(Z['npx'][f]); hit=False; false=False; io=0.0
        for m in regs:
            a_=m.sum(); i8=(m&d8).sum(); i16=(m&d16).sum()
            h=bool(i8>=0.3*a_ or i8>=75); fl=bool(i16<0.1*a_) or (sp<0.05 and npx>=40 and E.still_wrong(Z,T,f))
            hit|=h and sp>=0.05; false|=fl; io=max(io,Q.iou(m,tmh))
        blobs=LK.leak_blobs(regs,tmh)
        rows.append(dict(f=f,t=float(T[f]),sp=sp,npx=npx,n=len(regs),hit=hit,false=false,iou=io,leak=len(blobs)))
        lines=[f"t {T[f]:.2f} s  f {f}  {'MOVING' if regs else 'still / none'}",f"truth speed {sp:.2f} m/s"]
        if blobs: lines.append(f"LEAK: {len(blobs)} false-pixel blob(s), max {max(x[0] for x in blobs)} px")
        frames.append(LK.draw_panel(clip.img(f),regs,tmh,lines,blobs))
    vp,pr,dc=LK.video(frames,f'{D}/vid51_{tag}_{name}.mp4',fps=15)
    L.insert(len(L), f'## {name}: video {vp} ({pr}; {dc})')
    nf=sum(r['false'] for r in rows); L.append(f'false-flag frames: {nf}/{len(rows)}')
    L.append(f"leak blobs: {sum(r['leak']>0 for r in rows)} frames with blobs, {sum(r['leak'] for r in rows)} blobs")
    L.append(f"labelled frames: {sum(r['n']>0 for r in rows)}")
    if name=='t170-174':
        mv=[r for r in rows if r['sp']>0.1 and r['npx']>=300]; on=mv[0]['f']
        lab=[r for r in rows if r['n']>0]; st=lab[0]['f'] if lab else None; en=lab[-1]['f'] if lab else None
        mid=[r for r in mv if st is not None and st<=r['f']<=en]; miss=[r['f'] for r in mid if not r['hit']]
        endmiss=[r['f'] for r in mv if en is not None and r['f']>en]
        ious=np.array([r['iou'] for r in mv if r['hit']])
        L.append(f'truth onset frame {on} ({T[on]:.2f} s); detected start {st} ({T[st]:.2f} s) -> offset {st-on:+d} frames')
        ona=on
        mva=lambda g: Z['tspeed'][g]>0.1 or abs(Z['yawr'][g])>E.YAWMV
        while True:   # walk back over rule-(a) moving frames, gaps <= 3 frames (same tolerance as still_wrong 'before')
            pr=[g for g in range(ona-4,ona) if g in fr and mva(g)]
            if not pr: break
            ona=min(pr) if all(mva(g) for g in range(min(pr),ona)) else max(pr)
            while ona-1 in fr and mva(ona-1): ona-=1
        L.append(f'rule (a) onset (spin in place before the translation counts as moving) frame {ona} ({T[ona]:.2f} s) -> offset_a {st-ona:+d} frames')
        L.append(f'truth last visible moving frame {mv[-1]["f"]} ({mv[-1]["t"]:.2f} s); detected end {en} ({T[en]:.2f} s) -> end misses {len(endmiss)}')
        L.append(f'middle frames {len(mid)}, misses {len(miss)} {miss}; all visible-moving frames hit {sum(r["hit"] for r in mv)}/{len(mv)}')
        L.append(f'outline IoU on hit visible-moving frames: median {np.median(ious):.3f}, p10 {np.percentile(ious,10):.3f}, min {ious.min():.3f}')
    L.append(''); L.append('| t | frame | speed | mask px | labelled | hit | false | leak | IoU |'); L.append('|---|---|---|---|---|---|---|---|---|')
    for r in rows: L.append(f"| {r['t']:.2f} | {r['f']} | {r['sp']:.2f} | {r['npx']} | {r['n']} | {int(r['hit'])} | {int(r['false'])} | {r['leak']} | {r['iou']:.2f} |")
    L.append('')
L.insert(0,f'# t51 gate (frozen {E.FROZEN}) (user clips, segment logic); segment+outline stage {1000*(time.time()-t_all)/nfr:.0f} ms/frame with cached t46-stage flows')
open('res/clips51.md','w').write('\n'.join(L)+'\n')
print('\n'.join(l for l in L if not l.startswith('|')))
