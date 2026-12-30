"""t68/drawrq68.py VN: draws every wrong re-acquisition (res/rqwrong_VN_{twin,sim,yard}.json 'reacq') as full-frame sheets original | T66c |
VN (t66/full66.py, truth green, confirmed magenta, held cyan) into draw/rqwrong_VN/<set>_<tag>_<frames>.jpg; prints a summary."""
import sys, json, subprocess, collections, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t68'; PY = '/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python'
VN = sys.argv[1]; od = f'{D}/draw/rqwrong_{VN}'; os.makedirs(od, exist_ok=True); n = 0
for k, st, sub in (('twin', 'fresh59', 'fresh59'), ('sim', 'sim', 'sim'), ('yard', 'yard61', 'yard61')):
    try: W = json.load(open(f'{D}/res/rqwrong_{VN}_{k}.json'))['reacq']
    except Exception: continue
    by = collections.defaultdict(list)
    for tag, f, oi in W: by[tag].append(f)
    for tag, fs in by.items():
        fs = sorted(set(fs))
        for i in range(0, len(fs), 6):
            ch = fs[i:i + 6]; out = f'{od}/{k}_{tag}_{ch[0]}-{ch[-1]}.jpg'
            subprocess.run([PY, f'{N}/t66/full66.py', st, tag, ','.join(map(str, ch)), f'{N}/t66/out/final_T66c/{sub}', f'{D}/out/final_{VN}/{sub}', out, 'T66c', VN], capture_output=True)
            n += len(ch)
print(f'drawrq68 {VN}: {n} wrong re-acquisition frames drawn into {od}')
