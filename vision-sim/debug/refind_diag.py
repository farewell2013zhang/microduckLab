# Why is the returning box not found again? Log every changed component re-find sees.
import sys; sys.path.insert(0,'.')
import numpy as np, cv2, carried_mask as C
K=[0]
orig=C.CarriedMask._moving_places
def logged(self,grey,H,cmap):
    if self.previous is not None and K[0] in WANT:
        h,w=self.shape
        before=cv2.warpPerspective(self.previous,H,(w,h)); seen=cv2.warpPerspective(np.full((h,w),255,np.uint8),H,(w,h))>0
        d=cv2.absdiff(grey,before); fl=float(np.median(d[seen]))+1
        ch=(d>6*fl)&cv2.erode(seen.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        ch=cv2.morphologyEx(ch.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        n,lab,st,cen=cv2.connectedComponentsWithStats(ch)
        canvas=np.zeros(self.shape,np.uint8); cv2.fillPoly(canvas,[self.poly.round().astype(np.int32)],1)
        lo=np.floor(self.poly.min(0)).astype(int); sz=np.ceil(self.poly.max(0)).astype(int)-lo+2
        cv=np.zeros((sz[1],sz[0]),np.uint8); cv2.fillPoly(cv,[(self.poly-lo).round().astype(np.int32)],1); area=cv.sum()
        here=self.poly.mean(0)
        print(f'frame {K[0]} state {self.state} poly centre {here.round()} area {area} flow {self.flow.round(1)}')
        for i in range(1,n):
            if st[i,4]<50: continue
            own=self._belongs(cmap[lab==i])
            print(f'   comp area {st[i,4]} centre {cen[i].round()} dist {np.hypot(*(cen[i]-here)):.0f} limit {4*np.sqrt(area)+40:.0f} own {own.mean():.2f} now {(own>.5).sum()} was {(own<=.5).sum()}')
    r=orig(self,grey,H,cmap)
    if K[0] in WANT: print('   places',[(p.round(),s.round()) for p,s in r])
    return r
C.CarriedMask._moving_places=logged
ou=C.CarriedMask.update
def upd(self,rgb,H):
    K[0]+=1; return ou(self,rgb,H)
C.CarriedMask.update=upd
WANT=set(range(140,172))
sys.argv=['x','302','walker_on_tile']
exec(open('debug/carry_test.py').read().replace("from carried_mask import CarriedMask","CarriedMask=C.CarriedMask"))
