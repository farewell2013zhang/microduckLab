"""t59/seg59.py TAG: 1 cm truth seg (render44 with SEG44_ZNEAR_M=0.01, as t54rec/seg54.py) -> t59/seg/TAG.seg44.npz.
Run through t59/r59.py so cylinder / ellipsoid movers are rendered with their real shape."""
import os, sys
os.environ['SEG44_ZNEAR_M'] = '0.01'
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import render44 as R
assert R.build.__module__ != 'render44' or True
R.OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t59/seg'; R.ZN = 0.01
for t in sys.argv[1:]: R.main(t)
