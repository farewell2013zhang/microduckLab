"""closeat.py RUN.jsonl: sim times where the live explore run called close_node (end of a loop-return goal with
result loop/noloop) - for slam_replay CLOSE_AT (17.34)."""
import sys, json
run = sys.argv[1]; ex = [json.loads(l) for l in open(run.replace('.jsonl', '.explore.jsonl'))]
goals = {e['goal'] for e in ex if e.get('kind') == 'loop' and e.get('result') in ('loop', 'noloop')}
last = {}
for l in open(run):
    if l.startswith('{"d_odom'):
        d = json.loads(l); g = int(d['goal'])
        if g in goals: last[g] = d['sim_t']
print(','.join(f'{last[g]:.2f}' for g in sorted(last)))
