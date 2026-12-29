"""Reviewer's added scenes for the 027a4 target-layer toy.  python scenes.py [name ...] [--debug]"""
import sys
import toy_nosnow as toy
from toy_nosnow import obj

def cross_cover(k):
    """target right 4px/f, lookalike left 4px/f, same lane, cross behind a cover 100 px wide."""
    out = []
    out.append(obj(1, 'target', 'green', 100 + 4 * (k + 1), 150, 140 + 4 * (k + 1), 190, 1))
    out.append(obj(2, 'twin', 'green', 500 - 4 * (k + 1), 150, 540 - 4 * (k + 1), 190, 1))
    out.append(obj(3, 'cover', 'blue', 260, 120, 380, 220, 2))
    return out

def cross_cover_lanes(k):
    """as above but different lanes (y offset 30 px) and different speeds 4 vs 6."""
    out = []
    out.append(obj(1, 'target', 'green', 100 + 4 * (k + 1), 140, 140 + 4 * (k + 1), 180, 1))
    out.append(obj(2, 'twin', 'green', 560 - 6 * (k + 1), 170, 600 - 6 * (k + 1), 210, 1))
    out.append(obj(3, 'cover', 'blue', 260, 110, 380, 230, 2))
    return out

def long_hide(n):
    def sc(k):
        out = []
        tx = min(150 + 6 * (k + 1), 264)
        out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
        if k >= 19:
            cy = 130 if k < n else 130 - 20 * (k - n + 1)
            if cy > -80:
                out.append(obj(3, 'cover', 'blue', 240, cy, 320, cy + 80, 2))
        return out
    return sc

def stop_then_twin(k):
    """target stops in plain view; a lookalike walks out from behind a cover beside it."""
    out = []
    tx = min(100 + 4 * (k + 1), 200)
    out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    out.append(obj(3, 'cover', 'blue', 300, 110, 400, 230, 2))
    if k >= 30:
        x = 340 - 4 * (k - 30)
        out.append(obj(2, 'twin', 'green', x, 150, x + 40, 190, 1))
    return out

def hidden_twin_reveal(k):
    """still lookalike under a cover from the start; target walks behind the same cover and stops;
    the cover leaves upward. Truly ambiguous? (target stops left part, twin in right part)"""
    out = []
    tx = min(100 + 4 * (k + 1), 230)
    out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    out.append(obj(2, 'twin', 'green', 300, 150, 340, 190, 1))
    cy = 110 if k < 60 else 110 - 20 * (k - 59)
    if cy > -130:
        out.append(obj(3, 'cover', 'blue', 210, cy, 360, cy + 120, 2))
    return out

def hidden_twin_reveal_far(k):
    """same, but the target stops where its motion says (right part) and the twin sits in the left part."""
    out = []
    tx = min(100 + 4 * (k + 1), 300)
    out.append(obj(1, 'target', 'green', tx, 150, tx + 40, 190, 1))
    out.append(obj(2, 'twin', 'green', 230, 150, 270, 190, 1))
    cy = 110 if k < 70 else 110 - 20 * (k - 69)
    if cy > -130:
        out.append(obj(3, 'cover', 'blue', 210, cy, 360, cy + 120, 2))
    return out

def exit_reenter(k):
    """target leaves the right edge at 8 px/f and comes back in at the left edge 40 frames later."""
    out = []
    if k < 40:
        x = 520 + 8 * (k + 1)
    else:
        x = -40 + 8 * (k - 70)
    out.append(obj(1, 'target', 'green', x, 150, x + 40, 190, 1))
    out.append(obj(3, 'cover', 'blue', 100, 40, 160, 100, 2))
    return out

def exit_reenter_same(k):
    """target leaves the right edge, turns round outside and comes back in at the same edge."""
    out = []
    x = 520 + 8 * (k + 1) if k < 20 else 680 - 8 * (k - 20)
    out.append(obj(1, 'target', 'green', x, 150, x + 40, 190, 1))
    return out

def fast(k):
    """fast target 40 px/f behind a 60 px cover."""
    out = []
    x = 20 + 40 * (k + 1)
    out.append(obj(1, 'target', 'green', x, 150, x + 40, 190, 1))
    out.append(obj(3, 'cover', 'blue', 300, 110, 400, 230, 2))
    return out

def slow_gap(k):
    """slow target 2 px/f behind cover 1, across a 16 px visible gap, behind cover 2, out."""
    out = []
    x = 100 + 2 * (k + 1)
    out.append(obj(1, 'target', 'green', x, 150, x + 40, 190, 1))
    out.append(obj(3, 'cover', 'blue', 160, 110, 260, 230, 2))
    out.append(obj(4, 'cover', 'blue', 276, 110, 376, 230, 2))
    return out

def pan_tstop(k):
    """t_stop under a camera pan of 3 px/f (everything shifts; the layer gets no compensation)."""
    out = []
    for o in toy.t_stop(k):
        x0, y0, x1, y1 = o['rect']
        d = -3 * (k + 1)
        o['rect'] = (x0 + d, y0, x1 + d, y1)
        out.append(o)
    return out

def reverse_then_hide(k):
    """target moves right 6 px/f, reverses in view, walks back behind a cover, comes out the other side."""
    out = []
    x = 300 + 6 * (k + 1) if k < 15 else 390 - 6 * (k - 14)
    out.append(obj(1, 'target', 'green', x, 150, x + 40, 190, 1))
    out.append(obj(3, 'cover', 'blue', 160, 110, 260, 230, 2))
    return out

def video5_tele_lookalike_free(k):
    """video5 teleport but with no twin C at all."""
    return [o for o in toy.video5(k) if o['id'] != 2]

NEW = {
    'cross_cover': (cross_cover, 110, 'target re-claimed on the right; twin never'),
    'cross_cover_lanes': (cross_cover_lanes, 90, 'lanes+speeds differ: target re-claimed'),
    'long_hide_1500': (long_hide(1500), 1530, 're-claim after 1480 hidden frames'),
    'stop_then_twin': (stop_then_twin, 60, 'twin never; target held'),
    'hidden_twin_reveal': (hidden_twin_reveal, 75, 'ambiguous: no claim'),
    'hidden_twin_reveal_far': (hidden_twin_reveal_far, 85, 'ambiguous-ish: no claim / maybe target'),
    'exit_reenter': (exit_reenter, 85, 'report'),
    'exit_reenter_same': (exit_reenter_same, 45, 'human: re-claim'),
    'fast': (fast, 14, 're-claim'),
    'slow_gap': (slow_gap, 160, 're-claim each time'),
    'pan_tstop': (pan_tstop, 50, 're-claim'),
    'reverse_then_hide': (reverse_then_hide, 60, 're-claim'),
    'video5_tele_no_twin': (video5_tele_lookalike_free, 50, 'report'),
}
toy.SCENES.update(NEW)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    toy.DEBUG = '--debug' in sys.argv
    pr = dict(eps_out=0.05, pi_else=1e-3, b_scale=1.0, lookalike_pseudo=0.5)
    for n in args or [n for n in NEW if not n.startswith('long')]:
        r = toy.run(n, pr, verbose='--quiet' not in sys.argv)
        print(f'   RESULT {n}: non-target claims {r["other_claims"]}, max P(non-target) {r["worst_other"]:.2e}, target claimed {r["target_claim"]}/{r["target_visible"]}', flush=True)
