"""t48/gate48.py: T47 gate on the 2 user clips with the FROZEN T48 detector (eval49.FROZEN) -> res/clips49.md + videos draw/vid49_*.mp4"""
import sys, os, subprocess, time
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); os.chdir('/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, seg49 as SG, render44 as R4, core49 as C, eval49 as E
tag='t42v_l_s218'; clip=M.Clip(tag); T=clip.T; Z=clip.Z; S=dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
K9=np.ones((9,9),np.uint8); K17=np.ones((17,17),np.uint8); D='draw'; L=[]
def vid(frames,path):
    base,ext=os.path.splitext(path); k=2
    while os.path.exists(path): path=f'{base}_v{k}{ext}'; k+=1
    tmp=f'{D}/_tmp'; os.makedirs(tmp,exist_ok=True)
    for i,im in enumerate(frames): cv2.imwrite(f'{tmp}/{i:05d}.png',im)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','15','-i',f'{tmp}/%05d.png','-c:v','libx264','-pix_fmt','yuv420p','-tag:v','avc1','-crf','20',path],check=True)
    for f in os.listdir(tmp): os.remove(f'{tmp}/{f}')
    os.rmdir(tmp)
    pr=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,codec_tag_string,nb_frames,r_frame_rate','-of','csv=p=0',path],capture_output=True,text=True).stdout.strip()
    dec=subprocess.run(['ffmpeg','-v','error','-i',path,'-f','null','-'],capture_output=True,text=True)
    return path,pr,'decode ok' if dec.returncode==0 and not dec.stderr.strip() else 'DECODE ERR '+dec.stderr[:200]
t_all=time.time(); nfr=0
for name,a,b in [('t170-174',170.0,174.0),('t450-454',450.0,454.5)]:
    fr=[f for f in range(len(T)) if a-0.01<=T[f]<=b+0.01]; nfr+=len(fr)
    res,B=SG.run(clip,fr,None,log=lambda s: L.append('    '+s))
    rows=[]; frames=[]
    for f in fr:
        tm=R4.mask_of(S,f) if Z['npx'][f]>0 else np.zeros((640,360),bool)
        tmh=cv2.resize(tm.astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
        d8=cv2.dilate(tmh.astype(np.uint8),K9)>0; d16=cv2.dilate(tmh.astype(np.uint8),K17)>0
        regs=[o['track'][f] for o in res.values() if f in o['track'] and o['start']<=f<=o['end']]
        sp=float(Z['tspeed'][f]); npx=int(Z['npx'][f]); hit=False; false=False; io=0.0
        for m in regs:
            a_=m.sum(); i8=(m&d8).sum(); i16=(m&d16).sum()
            h=bool(i8>=0.3*a_ or i8>=75); fl=bool(i16<0.1*a_) or (sp<0.05 and npx>=40 and E.still_wrong(Z,T,f))
            hit|=h and sp>=0.05; false|=fl; io=max(io,Q.iou(m,tmh))
        rows.append(dict(f=f,t=float(T[f]),sp=sp,npx=npx,n=len(regs),hit=hit,false=false,iou=io))
        im=cv2.resize(clip.img(f),(360,640),interpolation=cv2.INTER_LINEAR); rt=im.copy(); ov=rt.copy()
        for m in regs: ov[cv2.resize(m.astype(np.uint8),(360,640),interpolation=cv2.INTER_NEAREST)>0]=(0,0,255)
        rt=cv2.addWeighted(ov,0.45,rt,0.55,0)
        for m in regs:
            cs,_=cv2.findContours(cv2.resize(m.astype(np.uint8),(360,640),interpolation=cv2.INTER_NEAREST),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt,cs,-1,(0,0,255),2)
        cs,_=cv2.findContours(cv2.resize(tmh.astype(np.uint8),(360,640),interpolation=cv2.INTER_NEAREST),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt,cs,-1,(0,255,0),2)
        pan=np.hstack([im,np.full((640,4,3),255,np.uint8),rt])
        cv2.putText(pan,f"t {T[f]:.2f} s  {'MOVING' if regs else 'still / none'}",(372,26),0,0.7,(255,255,255),2)
        cv2.putText(pan,f"truth speed {sp:.2f} m/s",(372,52),0,0.55,(255,255,255),2)
        cv2.putText(pan,'red = detected mover (filled)  green = truth',(372,628),0,0.45,(255,255,255),1)
        cv2.putText(pan,'original',(8,26),0,0.7,(255,255,255),2)
        frames.append(pan)
    vp,pr,dc=vid(frames,f'{D}/vid49_{tag}_{name}.mp4')
    L.insert(len(L), f'## {name}: video {vp} ({pr}; {dc})')
    nf=sum(r['false'] for r in rows); L.append(f'false-flag frames: {nf}/{len(rows)}')
    if name=='t170-174':
        mv=[r for r in rows if r['sp']>0.1 and r['npx']>=300]; on=mv[0]['f']
        lab=[r for r in rows if r['n']>0]; st=lab[0]['f'] if lab else None; en=lab[-1]['f'] if lab else None
        mid=[r for r in mv if st is not None and st<=r['f']<=en]; miss=[r['f'] for r in mid if not r['hit']]
        endmiss=[r['f'] for r in mv if en is not None and r['f']>en]
        ious=np.array([r['iou'] for r in mv if r['hit']])
        L.append(f'truth onset frame {on} ({T[on]:.2f} s); detected start {st} ({T[st]:.2f} s) -> offset {st-on:+d} frames')
        L.append(f'truth last visible moving frame {mv[-1]["f"]} ({mv[-1]["t"]:.2f} s); detected end {en} ({T[en]:.2f} s) -> end misses {len(endmiss)}')
        L.append(f'middle frames {len(mid)}, misses {len(miss)} {miss}; all visible-moving frames hit {sum(r["hit"] for r in mv)}/{len(mv)}')
        L.append(f'outline IoU on hit visible-moving frames: median {np.median(ious):.3f}, p10 {np.percentile(ious,10):.3f}, min {ious.min():.3f}')
    L.append(''); L.append('| t | frame | speed | mask px | labelled | hit | false | IoU |'); L.append('|---|---|---|---|---|---|---|---|')
    for r in rows: L.append(f"| {r['t']:.2f} | {r['f']} | {r['sp']:.2f} | {r['npx']} | {r['n']} | {int(r['hit'])} | {int(r['false'])} | {r['iou']:.2f} |")
    L.append('')
L.insert(0,f'# t49 gate (frozen {E.FROZEN}) (user clips, segment logic); segment+outline stage {1000*(time.time()-t_all)/nfr:.0f} ms/frame with cached t46-stage flows')
open('res/clips49.md','w').write('\n'.join(L)+'\n')
print('\n'.join(l for l in L if not l.startswith('|')))
