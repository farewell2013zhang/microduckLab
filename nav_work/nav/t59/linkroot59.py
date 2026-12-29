"""t59/linkroot59.py TAG [TAG ...]: symlinks of every input a T59 eval needs into t59/root (diag45/out, t53/runs, t53/seg, t34/runs), so the
eval modules (paths re-pointed by evalrun59 / the t59 scorer) read only from there. Twin tags (t59?_l_sNNN): pose/cases/depth from diag45/out,
frames + mover.txt from t59/runs, seg from t59/seg. vision-sim tags (vs59*): everything from t59/vsim. Missing input -> exit 1."""
import sys, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; R = f'{D}/root'
for d in ('diag45/out', 't53/runs', 't53/seg', 't34/runs'): os.makedirs(f'{R}/{d}', exist_ok=True)
def ln(src, dst):
    if not os.path.exists(src): sys.exit(f'missing {src}')
    if not os.path.lexists(dst): os.symlink(src, dst)
for tag in sys.argv[1:]:
    if tag.startswith('vs59'):
        V = f'{D}/vsim'; pd, rd, sd = f'{V}/out', f'{V}/runs', f'{V}/seg'
    else: pd, rd, sd = f'{N}/diag45/out', f'{D}/runs', f'{D}/seg'
    for x in ('pose45.npz', 'cases45.json', 'depth45.npz'): ln(f'{pd}/{tag}.{x}', f'{R}/diag45/out/{tag}.{x}')
    ln(f'{rd}/{tag}_frames', f'{R}/t53/runs/{tag}_frames'); ln(f'{rd}/{tag}.mover.txt', f'{R}/t34/runs/{tag}.mover.txt')
    ln(f'{sd}/{tag}.seg44.npz', f'{R}/t53/seg/{tag}.seg44.npz')
print('linked', len(sys.argv) - 1, 'tags')
