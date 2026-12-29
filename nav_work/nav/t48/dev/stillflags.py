"""draw the frames with a region on a truly still target (criterion 1b) for both sets: PNG + 1 s before/after H.264 video"""
import sys, glob, pickle, os, subprocess; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t48'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, render44 as R4, eval48 as E, post48 as P
DR='/Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval'
for sset in ('held','tune'):
  for tag in E.SETS[sset]:
    clip=M.Clip(tag); Z=clip.Z; T=clip.T; S=dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz')); FR={}
    for fn in glob.glob(f'{E.OUT}/{tag}_*.pkl'):
        c=pickle.load(open(fn,'rb')); FR.update(c['frames'])
    def truth(f):
        tm=R4.mask_of(S,f) if Z['npx'][f]>0 else np.zeros((640,360),bool); t=cv2.resize(tm.astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
        return t, cv2.dilate(t.astype(np.uint8),E.K9)>0, cv2.dilate(t.astype(np.uint8),E.K17)>0
    J=__import__('json').load(open(f'res/eval48_{sset}.json')); ev=set()
    for r in J['res']: pass
    bad=[f for f in sorted(FR) if Z['tspeed'][f]<0.05 and Z['npx'][f]>=40 and FR[f] and any(P.classify(P.unpack(p),*truth(f)[1:])[0] for _,p in FR[f])]
    if not bad: continue
    cl=[[bad[0]]]
    for x in bad[1:]: cl[-1].append(x) if x-cl[-1][-1]<=5 else cl.append([x])
    bad=max(cl,key=len)
    f=bad[len(bad)//2]; g0=int(np.searchsorted(T,T[bad[0]]-1)); g1=int(np.searchsorted(T,T[bad[-1]]+1))
    name=f'v{sset}_still_{tag}_f{f}'; path=f'{DR}/{name}.mp4'; k=2
    while os.path.exists(path): path=f'{DR}/{name}_v{k}.mp4'; k+=1
    tmp=f'{DR}/_t'; os.makedirs(tmp,exist_ok=True); pngp=None
    for i,g in enumerate(range(g0,g1+1)):
        im=cv2.resize(clip.img(g),(360,640)); rt=im.copy(); ov=rt.copy(); regs=[P.unpack(p) for _,p in FR.get(g,[])]
        for m in regs: ov[cv2.resize(m.astype(np.uint8),(360,640),interpolation=cv2.INTER_NEAREST)>0]=(0,0,255)
        rt=cv2.addWeighted(ov,0.45,rt,0.55,0)
        for m,col in [(truth(g)[0],(0,255,0))]+[(m,(0,0,255)) for m in regs]:
            cs,_=cv2.findContours(cv2.resize(m.astype(np.uint8),(360,640),interpolation=cv2.INTER_NEAREST),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt,cs,-1,col,2)
        sp=Z['tspeed'][g]; ts='truth: MOVING %.2f'%sp if sp>0.1 else 'truth: still' if sp<0.05 else 'truth: slow %.2f'%sp
        ds='detector: no output' if g not in FR else ('detector: MOVER' if regs else 'detector: nothing')
        pan=np.hstack([im,np.full((640,4,3),255,np.uint8),rt]); cv2.putText(pan,f't {T[g]:.2f} s  {ts} | {ds}',(6,22),0,0.5,(255,255,255),2)
        cv2.imwrite(f'{tmp}/{i:05d}.png',pan)
        if g==f:
            pngp=f'{DR}/{sset}_still_{tag}_f{f}.png'; k=2
            while os.path.exists(pngp): pngp=f'{DR}/{sset}_still_{tag}_f{f}_v{k}.png'; k+=1
            cv2.imwrite(pngp,cv2.resize(pan,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_AREA))
    subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','15','-i',f'{tmp}/%05d.png','-c:v','libx264','-pix_fmt','yuv420p','-tag:v','avc1','-crf','20',path],check=True)
    for x in os.listdir(tmp): os.remove(f'{tmp}/{x}')
    os.rmdir(tmp)
    pr=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,codec_tag_string,nb_frames','-of','csv=p=0',path],capture_output=True,text=True).stdout.strip()
    dec=subprocess.run(['ffmpeg','-v','error','-i',path,'-f','null','-'],capture_output=True,text=True)
    print(sset,tag,'still-target flag frames',bad,'t %.2f'%T[f],pngp,path,pr,'decode ok' if dec.returncode==0 and not dec.stderr.strip() else 'DECODE ERR')
