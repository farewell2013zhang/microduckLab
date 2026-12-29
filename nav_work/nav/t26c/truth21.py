"""t21/truth21.py TAG...: T19 truth v19 (t19/truth/truth19.py, near-plane clipping + close-range unknowns) for t21/runs live runs -> t21/truth/TAG.truth19.npz"""
import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/truth')
import geom19, truth19
R = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t26c/runs'
truth19.RUNS9 = R; truth19.geom = lambda tag: geom19.geom(tag, R); truth19.OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t26c/truth'
for t in sys.argv[1:]: truth19.main(t)
