import sys
sys.argv = ['x', '2', '0.5', '15', '0.5']
src = open('mh3.py').read().replace("for s in (8, 9, 10, 11, 13, 14):", "for s in (8,):")
src = src.replace("        if conf >= CONF and abs(off) <= GATE:", "        print(f'{m:5.1f} m conf {conf:.2f} off {off:+6.1f} residual {((terr[k1]-corr[k1]+180)%360-180):+6.1f}', 'USE' if conf >= CONF and abs(off) <= GATE else '')\n        if conf >= CONF and abs(off) <= GATE:")
exec(src)
