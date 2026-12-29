"""t54rec/seg54.py TAG: 1 cm truth seg (render44 SEG44_ZNEAR_M=0.01, twin MuJoCo of the vision-sim venv is 3.17: as t53/truth53.py) -> t54rec/seg/TAG.seg44.npz"""
import os, sys
os.environ['SEG44_ZNEAR_M'] = '0.01'
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import render44 as R
R.OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t54rec/seg'; R.ZN = 0.01
for t in sys.argv[1:]: R.main(t)
