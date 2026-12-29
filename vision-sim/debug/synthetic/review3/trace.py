# Run a script with tracing of _moving_places/_region_step/_surface_moved results. argv: script args...
import sys,runpy
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import carried_mask as C, numpy as np
orig_rs=C.CarriedMask._region_step; orig_sm=C.CarriedMask._surface_moved; orig_mp=C.CarriedMask._moving_places
def rs(self,region,H,own,before=None):
    out=orig_rs(self,region,H,own,before)
    ys,xs=np.nonzero(region)
    print(f'   [region_step ref={before is not None} n={region.sum()} box=({xs.min()},{ys.min()})-({xs.max()},{ys.max()}) step={out[0]} moved={out[1]} new={out[2]} grew={out[3]}]')
    return out
def sm(self,sample,sg,where,el,eg,valid,there_now):
    out=orig_sm(self,sample,sg,where,el,eg,valid,there_now)
    print(f'     [surface there_now={there_now} n={where.sum()} bright={np.median(sg):.0f} noise={self.noise:.1f} moved={out}]')
    return out
def mp(self,*a):
    out=orig_mp(self,*a); print(f'   [moving_places {len(out)}]'); return out
C.CarriedMask._region_step=rs; C.CarriedMask._surface_moved=sm; C.CarriedMask._moving_places=mp
script=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(script,run_name='__main__')
