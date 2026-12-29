"""close_frames.py RUN: frames with truth clearance < 1 cm (scorer geometry), with mode, command, truth pose and goal."""
import json,sys
H="/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053"; sys.path.insert(0,H)
run=sys.argv[1]; G="/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
sys.argv=["x",G+run+".jsonl"]; src=open(H+"/score_run.py").read(); ns={"__file__":H+"/score_run.py"}
exec(src[:src.index("clr = [clearance")],ns)
R=ns["R"];cl=ns["clearance"]
E=[json.loads(l) for l in open(G+run+".explore.jsonl")]
starts=[(d["t"],d["goal"]) for d in E if "t" in d and "goal" in d]
for k,r in enumerate(R):
    c=cl(r["truth"],False)
    if c<0.01:
        g=max([s for s in starts if s[0]<=r["t"]],default=(0,-1))[1]
        print(k,round(r["t"],2),round(100*c,2),r["mode"][:70],r["vx"],r["vyaw"],[round(v,3) for v in r["truth"]],"goal",g)
