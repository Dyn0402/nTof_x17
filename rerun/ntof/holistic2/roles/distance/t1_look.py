"""T1: matched muons ref R -> position arm O.  Global: point P_R (strip plane) and direction; line reaches plane of O."""
import numpy as np, pandas as pd, sys
from ntof_tracking.reco import geometry as G
D='/media/ucla/work/ntof_pass2/holistic2/distance/'
for ro in ['AD','CD','AB','CB','DA','DC']:
    r,o=ro
    d=pd.read_parquet(D+f'cache/pair_{ro}.parquet')
    d=d[d.x_quality_ok&d.y_quality_ok&(d.x_rank==0)&(d.y_rank==0)&d.y_quality_ok_o]
    wr,ur,wo,uo=G.W_HAT[r],G.U_HAT[r],G.W_HAT[o],G.U_HAT[o]
    P=d[['p0_x','p0_y','p0_z']].to_numpy(float); Q=d[['p0_x_o','p0_y_o','p0_z_o']].to_numpy(float)
    for nm in ['','_nomap']:
        tx,ty=d['tanx'+nm].to_numpy(float),d['tany'+nm].to_numpy(float)
        s=np.sign(ur@wo)       # +1 if u_R points to O
        dist=G.STRIP_DIST[o]-s*(P@ur)    # tangential distance to plane O along ur*s
        w=-dist/(-s*tx)*-1     # w coordinate change (along wr): du = tx*dw  => dw = s*dist/tx
        dw=s*dist/tx
        yp=P[:,1]+ty*dw; zp=(P@wr)+dw   # along wr
        ry=Q[:,1]-yp; rz=(Q@wr)-zp
        ok=(dw<0)&(np.abs(tx)>.15)&(np.abs(tx)<.7)&(np.abs(ty)<.7)&(np.abs(ty)>.1)
        m=ok&(abs(ry)<40)&(abs(rz)<60)
        hh=np.histogram(ry[ok&(abs(rz)<60)],np.arange(-200,201,20))[0]
        print(ro,nm,'cand',ok.sum(),'match',m.sum(),'med ry',np.round(np.median(ry[m]),2),'rz',np.round(np.median(rz[m]),1),hh)
