"""t63/proto.py ROOTK TAG A B OUT CFG: run seg63 on frames A..B of TAG (persistent flow cache t63/proto_cache/TAG), save bodies + logs + objects"""
import sys, os, pickle, time
rootk, tag, a, b, outp, cfg = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
os.environ['PROTO'] = '1'
sys.argv = ['evalrun63.py', cfg, '0', '1', 'proto', rootk, tag]
try: exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t63/evalrun63.py').read())
except ImportError as e: assert str(e) == 'proto', e
import numpy as np
cd = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t63/proto_cache/{tag}'; os.makedirs(cd, exist_ok=True)
clip = M.Clip(tag); logs = []; t0 = time.time()
res, B = SG.run(clip, list(range(a, b + 1)), cd, log=lambda s: logs.append(s), store=True)
ms = 1000 * (time.time() - t0) / (b - a + 1)
pk = np.packbits
BB = {f: [dict(kind=x['kind'], strict=x['strict'], area=x['area'], bc=x.get('bc', False), body=pk(x['body']), orig=pk(x['orig']) if 'orig' in x else None, bctry=pk(x['bctry']) if 'bctry' in x else None,
               tests=x['tests'], bcn=x.get('bcn'), contra=x.get('contra')) for x in L] for f, L in B.items()}
fr = {f: [(oi, pk(o['track'][f])) for oi, o in res.items() if f in o['track'] and o['start'] <= f <= o['end']] for f in range(a, b + 1)}
pickle.dump(dict(tag=tag, a=a, b=b, ms=ms, B=BB, frames=fr, logs=logs, objs={oi: (o['start'], o['end'], o['seeds']) for oi, o in res.items()}), open(outp, 'wb'))
print('done', tag, a, b, 'ms/frame', round(ms), 'objs', {oi: (o['start'], o['end']) for oi, o in res.items()}, 'BC logs', sum('BC' in s for s in logs))
