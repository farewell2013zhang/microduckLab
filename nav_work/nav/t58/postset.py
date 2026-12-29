"""t53d/postset.py NAME DET TAG [TAG ...]: score DET chunk outputs of set NAME (t53d/out/sets/NAME/DET) with the T51 post51 rules (t53d/post53
= t53c copy, same scorer as T53) -> res/sets/eval53_NAME_DET.md/.json (+ worst-case PNG / H.264 videos in draw/sets/NAME_DET/), then
every wrong scored frame drawn (original | result, magenta outline + hatch) -> draw/sets/NAME_DET/wrong/, list res/sets/wrong_NAME_DET.txt"""
import sys, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t58'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, D)
name, det, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
import eval53 as E, post53 as P, truth58 as TRU
key = f'{name}_{det}{TRU.SUF}'; E.SETS[key] = tags; E.OUT = f'{D}/out/sets/{name}/{det}'
NODRAW = TRU.SUF != ''   # old truth: tables + lists only (drawings only on the fixed truth)
P.RES = f'{D}/res/sets'; P.DRAW = f'{D}/draw/sets/{key}' if not NODRAW else f'{D}/dev/olddraw/{key}'; os.makedirs(P.RES, exist_ok=True); os.makedirs(P.DRAW, exist_ok=True)
P.main(key)
import drawset; drawset.draw(E.OUT, tags, f'{P.DRAW}/wrong', f'{P.RES}/wrong_{key}.txt', det, nodraw=NODRAW)
