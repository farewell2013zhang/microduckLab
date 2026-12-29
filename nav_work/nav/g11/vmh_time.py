import sys, os, time, numpy as np, cv2
os.environ.setdefault('GDATA', '4')
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
src = src.replace("seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]", "seed = sys.argv[1]; draw = []")
exec(src)
ims = [cv2.imread(f'{CAM}/{fr[i][0]:05d}.jpg') for i in range(100, 2000, 95)]
print('image', ims[0].shape)
t0 = time.time(); E = [edges(im) for im in ims]; t1 = time.time()
for e in E: cv2.HoughLinesP(e.astype(np.uint8) * 255, 1, np.pi / 360, 30, minLineLength=40, maxLineGap=4)
t2 = time.time()
print(f'edges {1000 * (t1 - t0) / len(ims):.1f} ms/frame, hough {1000 * (t2 - t1) / len(ims):.1f} ms/frame (Python/OpenCV, M1)')
