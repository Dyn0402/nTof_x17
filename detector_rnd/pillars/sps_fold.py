import sys, os, glob, numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(HERE,'..','..')
os.environ.setdefault('SPS_REGION_DATA','/media/ucla/work/pillars/eos/cosmic_bench/x17rerun/sps_region')
sys.path[:0]=[HERE,os.path.join(R,'rerun','sps_region')]
import common as C; from fold import *
d=C.load_tel('run63'); a=C.align(d); good=(np.abs(a['rx'])<1.5)&(np.abs(a['ry'])<1.5)
e=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(C.DATA+'/eff/*'))],ignore_index=True)
def T(q): tx,ty=C.telescope_at(q); return np.column_stack([tx,ty,np.ones(len(q))])
bX=np.linalg.lstsq(T(d)[good],d.d4_x_c_pos.values[good],rcond=None)[0]; bY=np.linalg.lstsq(T(d)[good],d.d4_y_c_pos.values[good],rcond=None)[0]
px,py=T(e)@bX,T(e)@bY
amp={};hit={}
for v,p in (('x',px),('y',py)):
    c=np.column_stack([e[f'{v}_c{i}'] for i in range(4)]); A=np.column_stack([e[f'{v}_a{i}'] for i in range(4)])
    A=np.where(np.abs(c-p[:,None])<2,A,np.nan); hit[v]=np.isfinite(A).any(1); amp[v]=np.nanmax(np.where(np.isfinite(A),A,-1),1)
both=hit['x']&hit['y']
# live-band map: 1-mm x bins with efficiency > 0.6
xb=np.arange(100,300,1.); H=np.histogram(px,xb)[0]; Hh=np.histogram(px[both],xb)[0]; eff=Hh/np.maximum(H,1)
print('eff profile x:',' '.join(f'{x:.0f}:{q:.2f}({n})' for x,q,n in zip(xb,eff,H) if n>100))
live=np.zeros(len(px),bool); ix=np.clip(np.digitize(px,xb)-1,0,len(eff)-1); live=(eff[ix]>0.75)&(H[ix]>100)
yb=np.arange(100,300,2.); Hy=np.histogram(py[live],yb)[0]; Hyh=np.histogram(py[live&both],yb)[0]
print('eff profile y (live):',' '.join(f'{x:.0f}:{q:.2f}({n})' for x,q,n in zip(yb,Hyh/np.maximum(Hy,1),Hy) if n>100))
np.savez('/media/ucla/work/pillars/sps63.npz',px=px,py=py,both=both,hx=hit['x'],hy=hit['y'],ax=amp['x'],ay=amp['y'],live=live,bxs=e.bx_size,bys=e.by_size,fxs=e.fx_size,fys=e.fy_size,bx=e.bx_p,by=e.by_p)
sel=live&(py>150)&(py<262)
for nm,w,m in (('eff both',both.astype(float),sel),('eff x',hit['x'].astype(float),sel),('eff y',hit['y'].astype(float),sel),
               ('ln(ax+ay) | both',np.log(np.maximum(amp['x']+amp['y'],1)),sel&both)):
    x,y,ww=px[m],py[m],w[m]; fx,fy,r,mu,ok=fold(x,y,ww)
    A,eA=lattice_z(x[ok],y[ok],r[ok]); print(f'\n{nm}: n {ok.sum()} mean {ww[ok].mean():.3f}  dip at Gerber phase {A:+.4f} +- {eA:.4f} ({A/eA:+.1f} sigma)')
    print('  radial:',' '.join(f'{q[0]:.2f}:{q[1]:+.4f}±{q[2]:.4f}' for q in radial(fx,fy,r,mu,ok,[0,.2,.4,.6,.8,1.1,1.5,2,2.6,3.4])))
    # phase scan and null pitches
    g=np.arange(NB)*PITCH/NB
    for p in (PITCH,3.9,5.46,4.29,5.07):
        _,_,r2,_,ok2=fold(x,y,ww,p=p); best=[]
        gg=np.arange(24)*p/24
        Z=np.array([[ (lambda q:q[0]/q[1])(lattice_z(x[ok2],y[ok2],r2[ok2],p,(u,v))) for v in gg] for u in gg])
        k=np.unravel_index(Z.argmax(),Z.shape); print(f'  pitch {p:.2f}: best Z {Z.max():5.1f} at ({gg[k[0]]:.2f},{gg[k[1]]:.2f}); min Z {Z.min():.1f}')
