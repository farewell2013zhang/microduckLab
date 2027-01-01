"""t80/cases80.py OLD.pkl NEW.pkl OUTDIR: zoomed crop panels for the 4 user cases (s233 f2306), rows = bt4 code (V5=0) / bt5 code.
Panels per row: original | kept curves (red) + completions (cyan) + shadow candidates (green) | region boundaries (red)."""
import sys, os, subprocess, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
old, new, od = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
CASES = [('case1_tan_patch_vs_pillar', 40, 20, 110, 80, 6), ('case2_far_ball', 50, 125, 85, 155, 10),
         ('case3_table_legs', 0, 140, 45, 200, 8), ('case4_pillar_base_line', 128, 148, 180, 168, 10)]
for name, x0, y0, x1, y1, z in CASES:
    rows = []
    for lab, pk in (('bt4 (V5=0)', old), ('bt5', new)):
        tmp = f'{od}/_{name}.png'
        subprocess.run([PY, f'{D}/crop80.py', pk, str(x0), str(y0), str(x1), str(y1), str(z), tmp], check=True)
        im = cv2.imread(tmp); os.remove(tmp)
        bar = np.full((22, im.shape[1], 3), 255, np.uint8); cv2.putText(bar, f'{lab}: original | kept curves red, completions cyan | region boundaries', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.concatenate([bar, im], 0))
    cv2.imwrite(f'{od}/{name}.png', np.concatenate(rows, 0))
print('cases done')
