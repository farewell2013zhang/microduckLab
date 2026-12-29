"""t65/bgsum65.py DIR: sum of the bgstat_*.json of a hold65 output tree (item-4 counts) + unknown frames of s300 / s321 tags."""
import sys, glob, json, os
t = {'held': {}, 'conf': {}}; unk = {}
for fn in glob.glob(f'{sys.argv[1]}/**/bgstat_*.json', recursive=True):
    d = json.load(open(fn)); tag = os.path.basename(fn)[7:-5]
    for k in t:
        for q, v in d[k].items():
            if q != 'unkl': t[k][q] = t[k].get(q, 0) + v
    if 's300' in tag or 's321' in tag: unk[tag] = (d['held'].get('unkf', 0), d['held'].get('calls', 0), d['conf'].get('unkf', 0), d['conf'].get('calls', 0))
print('bgstat', json.dumps(t))
print('unknown frames s300/s321 (held unk/calls, confirmed unk/calls): total', [sum(v[i] for v in unk.values()) for i in range(4)], {k: v for k, v in unk.items() if v[0] or v[2]})
