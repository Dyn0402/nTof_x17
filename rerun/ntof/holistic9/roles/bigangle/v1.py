import pandas as pd,numpy as np
r=pd.read_parquet('rest2.parquet'); R=pd.read_parquet('mod_all.parquet'); r['H']=r.Vy+35; R['H']=R.vy; H=[-250,-150,-100,-45,-15,15,45,100,150,250]
for nm,p in (('AD',['AD']),('CD',['CD']),('AB',['AB']),('BC',['BC']),('all',['AD','CD','AB','BC'])):
    for lo,hi in ((0,60),(60,150),(150,300)):
        z=r[r.pair.isin(p)&(r.doca<25)&(r.vax>=lo)&(r.vax<hi)]; m=R[R.pair.isin(p)&(R.doca<25)&(R.vax>=lo)&(R.vax<hi)]; print(nm,(lo,hi),'height',H if (nm,lo)==('AD',0) else '',np.histogram(z.H,H)[0],np.histogram(m.H,H,weights=m.w)[0].round(1))
z=r[(r.doca<25)&(r.vax<250)&(r.H.abs()<150)]; X=np.arange(-250,251,50); print('map: rows z from -250, columns x from -250'); print(np.histogram2d(z.Vz,z.Vx,[X,X])[0].astype(int))
