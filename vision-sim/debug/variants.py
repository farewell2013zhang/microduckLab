import sys; sys.path.insert(0,'.')
import numpy as np,track_sim as T
cases=[('approach',1),('crossing',2),('fast',1),('two_objects',2),('low_contrast',0),('circle',2)]
V={'soft':dict(remember_frames=0),'soft+find':{},'soft+find+cut.5':dict(colour_cut=.5),'soft+cut.5':dict(remember_frames=0,colour_cut=.5)}
for name,a in V.items():
    out=[]
    for n,s in cases:
        x=T.run(n,15,s,False,T.build_model(T.TARGET_RGBA.get(n,T.RED)),v2=True,**a); out.append((n[:6],s,x['locked_pct'],x['not_object_frames'],x['drops'].get('found_again',0)))
    print(name.ljust(16),'mean %.1f'%np.mean([o[2] for o in out]),out,flush=True)
