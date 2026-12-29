"""t53/truth53.py TAG: seg44 truth masks re-rendered with the near plane at 1 cm (render44 with SEG44_ZNEAR_M=0.01, twin MuJoCo 3.10.0)
-> t53/seg/TAG.seg44.npz (seg44/seg originals kept)."""
import os, sys
os.environ['SEG44_ZNEAR_M'] = '0.01'
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import render44 as R
R.OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/seg'; R.ZN = 0.01
for t in sys.argv[1:]: R.main(t)
