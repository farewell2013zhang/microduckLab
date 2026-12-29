"""t62/diag/cats62.py: miss categories (priority order, first match = primary), fixed after the first property table (2026-12-27)."""
CATS = [
    ('entering view (no truth at f-1)', lambda r: r['vimg'] is None),
    ('close-up >= 5000 px at the border', lambda r: r['size'] >= 5000 and r['border']),
    ('border / partly hidden', lambda r: r['border'] or r['partial']),
    ('small < 300 px', lambda r: r['size'] < 300),
    ('fast camera (rot > 2 deg/f or transl > 0.5 cm/f)', lambda r: r['crot'] is not None and (r['crot'] > 2.0 or r['ctr'] > 0.5)),
    ('camera tracks it (raw < 1, comp >= 1 px/f)', lambda r: r['vraw'] is not None and r['vraw'] < 1.0 and r['vimg'] >= 1.0),
    ('slow image motion < 1 px/f', lambda r: r['vimg'] is not None and r['vimg'] < 1.0),
    ('low contrast dE < 10', lambda r: r['dE'] is not None and r['dE'] < 10),
    ('just started / about to stop', lambda r: r['start'] or r['stop']),
    ('other (visible, mid-size, steady)', lambda r: True),
]
def prim(r):
    for n, fn in CATS:
        if fn(r): return n
