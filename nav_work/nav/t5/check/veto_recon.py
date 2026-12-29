"""reconstruct the 1 m / 1 min sample set before a veto: samples = frames with (unseen < 1 s or hold) and spread < 0.3;
estimate mode -> world via the frame's odom/truth pair; compare with the mover truth"""
import json, sys, numpy as np
fn, tv = sys.argv[1], float(sys.argv[2])
def tow(od, tr, p):
    c, s = np.cos(od[2]), np.sin(od[2]); dx, dy = p[0] - od[0], p[1] - od[1]
    bx, by = c * dx + s * dy, -s * dx + c * dy; C, S = np.cos(tr[2]), np.sin(tr[2])
    return np.array([tr[0] + C * bx - S * by, tr[1] + S * bx + C * by])
R = [json.loads(l) for l in open(fn) if l.startswith('{"d_odom')]
S = []
for r in R:
    if not (tv - 60 <= r['t'] <= tv): continue
    f = r['follow']; e = f.get('est')
    if not e or not f.get('on'): continue
    if (f.get('unseen', 99) < 1.0 or e.get('hold')) and e['spread'] < 0.3:
        S.append((r['t'], tow(r['odom'], r['truth'], e['mode']), np.array(f['mover_w']), bool(e.get('hold'))))
T = np.array([s[0] for s in S]); E = np.array([s[1] for s in S]); M = np.array([s[2] for s in S]); H = np.array([s[3] for s in S])
print(f'samples {len(S)} from t {T.min():.1f} to {T.max():.1f}; hold share {H.mean():.2f}')
m = E.mean(0)
print('estimate samples max dist from mean %.2f m; mover truth at those samples max dist from that mean %.2f m; estimate-vs-mover error median %.2f p90 %.2f m'
      % (np.hypot(*(E - m).T).max(), np.hypot(*(M - m).T).max(), np.median(np.hypot(*(E - M).T)), np.percentile(np.hypot(*(E - M).T), 90)))
# time clusters
gaps = np.where(np.diff(T) > 2)[0]
st = 0
for g in list(gaps) + [len(T) - 1]:
    seg = slice(st, g + 1)
    print(f'  t {T[st]:.1f}-{T[g]:.1f}: n {g+1-st}, hold {H[seg].mean():.2f}, est-mover err median {np.median(np.hypot(*(E[seg]-M[seg]).T)):.2f} m')
    st = g + 1
