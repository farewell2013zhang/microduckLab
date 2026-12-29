"""t7p/compare_p.py TAG...: one table row per run (T7o tags read from t7o, others from t7p): falls, retreats / retreat in-view %,
min drop all / retreat (score_retreat_o), in view % (follow truth), locked %, used obs on target %, wrong episodes (anal),
kept-visible % (score live_h), first correct lock: s after the mover is first visible (truth) and s after start (first frame)."""
import sys, json, re, subprocess, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
print('| run | falls | retreats/in-view% | min drop all/retreat m | in view % | locked % | kept-vis % | used on target % | wrong eps (s) | first correct lock: s after first visible / after start | w_still drops |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for tag in sys.argv[1:]:
    d = 't7o' if tag.startswith('t7o') else 't7p'; R = f'{N}/{d}/runs'
    rr = subprocess.run([f'{N}/../../.venvs/vision-sim/bin/python', f'{N}/t7o/score_retreat_o.py', f'{R}/{tag}.jsonl'], capture_output=True, text=True).stdout.strip().splitlines()[-1].split('|')
    rr = [x.strip() for x in rr]
    an = open(f'{R}/anal_{tag}.log').read()
    lk = re.search(r'locked ([\d.]+)%', an).group(1); ot = re.search(r'on target \d+ \(([\d.]+)%\)', an).group(1)
    S = json.load(open(f'{R}/{tag}.score_live_h.json')); we = S['wrong']
    Z = np.load(f'{N}/{d}/frames_{tag}_live.npz'); T = np.load(f'{R}/{tag}.truth.npz')['sim_t'][:len(Z['on'])]
    fv = T[np.argmax(Z['vis'])] if Z['vis'].any() else np.nan; fo = T[np.argmax(Z['on'])] if Z['on'].any() else np.nan
    L = [json.loads(l) for l in open(f'{R}/{tag}.live.jsonl')]
    ws = sum(1 for x in L if x.get('w_still'))
    print(f"| {tag} | {rr[2]} | {rr[4]}/{rr[6]} | {rr[8]} | {rr[10]} | {lk} | {S['kept_vis_pct']:.1f} | {ot} | {we['events']} ({we['seconds']:.0f}) | {fo - fv:.1f} / {fo - T[0]:.1f} | {ws} |")
