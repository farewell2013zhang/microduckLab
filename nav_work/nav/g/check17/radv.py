import sys; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
import adv, robust, ye_rust
mode = sys.argv[1]
if mode == "robust": adv.est = robust.est
sys.argv = [sys.argv[0]] + sys.argv[2:]
exec(open("/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17/adv.py").read().split('if __name__ == "__main__":')[1].replace("\n    ", "\n"), vars(adv))
