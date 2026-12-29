"""t47/vmiss47.py: videos of the 5 worst misses from out/eval47 pkl masks (added file)."""
import sys, os, glob, pickle, subprocess
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e47'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, render44 as R4
tag='t42v_l_s233'; clip=M.Clip(tag); T=clip.T; Z=clip.Z; S=dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
FR={}
for fn in glob.glob(f'out/eval47/{tag}_*.pkl'):
    c=pickle.load(open(fn,'rb')); FR.update(c['frames'])
unp=lambda p: np.unpackbits(p)[:M.H*M.W].reshape(M.H,M.W).astype(bool)
D='draw/eval'; out=[]
for n,(a,b) in enumerate([(132.30,134.40),(434.52,436.38),(517.38,519.24),(547.92,549.78),(151.80,153.12)],1):
    fr=[f for f in range(len(T)) if a-1.0-0.01<=T[f]<=b+1.0+0.01]
    assert all(f in FR for f in fr), ('missing frames',n)
    frames=[]; st=[]
    for f in fr:
        sp=float(Z['tspeed'][f]); npx=int(Z['npx'][f])
        tst='not visible' if npx<40 else ('moving' if sp>0.1 else 'still')
        tm=R4.mask_of(S,f) if npx>0 else np.zeros((640,360),bool)
        tmh=cv2.resize(tm.astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
        regs=[unp(p) for _,p in FR[f]]
        im=cv2.resize(clip.img(f),(360,640)); rt=im.copy(); ov=rt.copy()
        for m in regs: ov[cv2.resize(m.astype(np.uint8),(360,640),interpolation=cv2.INTER_NEAREST)>0]=(0,0,255)
        rt=cv2.addWeighted(ov,0.45,rt,0.55,0)
        for m,col in [(tmh,(0,255,0))]+[(m,(0,0,255)) for m in regs]:
            cs,_=cv2.findContours(cv2.resize(m.astype(np.uint8),(360,640),interpolation=cv2.INTER_NEAREST),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt,cs,-1,col,2)
        pan=np.hstack([im,np.full((640,4,3),255,np.uint8),rt])
        inmiss=a-0.01<=T[f]<=b+0.01
        cv2.putText(pan,f"t {T[f]:.2f} s  {'[MISS]' if inmiss else ''}",(372,26),0,0.7,(255,255,255),2)
        cv2.putText(pan,f"truth: {tst} ({sp:.2f} m/s)",(372,52),0,0.55,(255,255,255),2)
        cv2.putText(pan,f"detector: {'MOVER' if regs else 'none'}",(372,76),0,0.55,(255,255,255),2)
        cv2.putText(pan,'red = detected (filled)  green = truth',(372,628),0,0.45,(255,255,255),1)
        cv2.putText(pan,'original',(8,26),0,0.7,(255,255,255),2)
        frames.append(pan); st.append((npx,sp,float(Z['dist'][f]),float(Z['we'][f]),bool(regs)))
    path=f'{D}/vmiss{n}_{tag}_t{a:.2f}-{b:.2f}.mp4'; k=2
    while os.path.exists(path): path=f'{D}/vmiss{n}_{tag}_t{a:.2f}-{b:.2f}_v{k}.mp4'; k+=1
    tmp=f'/private/tmp/claude-502/s/159838994743/scratchpad/vm{n}'; os.makedirs(tmp,exist_ok=True)
    for i,im in enumerate(frames): cv2.imwrite(f'{tmp}/{i:05d}.png',im)
    subprocess.run(['ffmpeg','-n','-loglevel','error','-framerate','15','-i',f'{tmp}/%05d.png','-c:v','libx264','-pix_fmt','yuv420p','-tag:v','avc1','-crf','20',path],check=True)
    for f in os.listdir(tmp): os.remove(f'{tmp}/{f}')
    os.rmdir(tmp)
    pr=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,codec_tag_string,nb_frames,r_frame_rate','-of','csv=p=0',path],capture_output=True,text=True).stdout.strip()
    dec=subprocess.run(['ffmpeg','-v','error','-i',path,'-f','null','-'],capture_output=True,text=True)
    s=np.array(st,float); mi=np.array([a-0.01<=T[f]<=b+0.01 for f in fr])
    o=f"{path} | {pr} | {'decode ok' if dec.returncode==0 and not dec.stderr.strip() else 'DECODE ERR'} | in-miss: npx med {np.median(s[mi,0]):.0f}, speed {np.median(s[mi,1]):.2f}, dist {np.median(s[mi,2]):.2f} m (min {s[mi,2].min():.2f} max {s[mi,2].max():.2f}), ego |we| med {np.median(np.abs(s[mi,3])):.3f} max {np.abs(s[mi,3]).max():.3f}, detector frames in miss {int(s[mi,4].sum())}/{mi.sum()}, in context {int(s[~mi,4].sum())}/{(~mi).sum()}"
    print(o,flush=True); out.append(o)
