"""t59/postset59.py NAME DET TAG [TAG ...]: score DET chunk outputs t59/out/sets/NAME/DET with the T58 scorer (post59 = post53 rules) ->
res/sets/eval59_NAME_DET.md/.json (+ worst-case PNG / H.264 videos in draw/NAME_DET/), then every wrong scored frame drawn (original | result,
magenta outline + hatch, green truth, cyan spill px) -> draw/NAME_DET/wrong/, list res/sets/wrong_NAME_DET.txt (old truth or NODRAW=1: lists only)."""
import sys, os
import sc59
name, det, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
import eval53 as E, post59 as P, truth59 as TRU, drawset59 as DS
ND = os.environ.get('NODRAW') == '1'   # pooled / per-recording tables without drawings (frames are drawn in the per-domain sets)
key = f'{name}_{det}{TRU.SUF}' + ('_nd' if ND else ''); E.SETS[key] = tags; E.OUT = f"{sc59.D}/out/sets/{os.environ.get('CDIR', name)}/{det}"   # CDIR: chunk dir shared by several sets
NODRAW = TRU.SUF != '' or ND
if ND and not TRU.SUF: P.SUF = '_nd0'   # post53: a non-empty SUF writes the table and skips worst-case PNGs / videos
P.RES = f'{sc59.D}/res/sets'; P.DRAW = f'{sc59.D}/draw/{key}' if not NODRAW else f'{sc59.D}/dev/olddraw/{key}'
os.makedirs(P.RES, exist_ok=True); os.makedirs(P.DRAW, exist_ok=True)
P.main(key)
DS.draw(E.OUT, tags, f'{P.DRAW}/wrong', f'{P.RES}/wrong_{key}.txt', det, nodraw=NODRAW)
