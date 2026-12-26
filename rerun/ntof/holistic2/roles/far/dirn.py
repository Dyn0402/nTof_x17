"""dirn.py -- inward share of single far tracks.  y = t(plastic)-t(wall) of the own arm, corrected for run block x group x bar, height, x and both amplitudes with near tracks (outward by construction).
Templates from the crossers with absolute direction (ref (a)): exit arm = outward, entry arm = inward (own arm fired).  Far tracks without a signal in the opposite wall = 'single'.  Cosmics: beam-off share from tail table.  -> dirn.csv"""
import numpy as np,pandas as pd
WE={'A':29.,'C':40.,'D':41.}; PE={'A':119.6,'C':159.6,'D':136.6}; O=[]
X=lambda z:np.c_[np.ones(len(z)),z.yw/100,(z.yw/100)**2,z.xw/100,(z.xw/100)**2,np.log(z.wmv/80),np.log(z.wmv/80)**2,np.log(z.pmv/200),np.log(z.pmv/200)**2]
for a in 'ACD':
    d=pd.read_parquet(f'cache/base_{a}.parquet'); d=d[d.own&(d.ms<74)&(d.wmv>WE[a])&(d.pmv>PE[a])&d.wboth].copy(); d['y']=d.tp-d.tw; d['xw']=d.x_local+100*d.tanx; d['yw']=d.y_local+100*d.tany; d=d[(d.xw.abs()<230)&(d.yw.abs()<230)]; d=d[d.y.abs()<6]; d['b']=pd.cut(d.run,[83,95,105,115,125,135,145,170]).cat.codes; d['r']=np.nan
    for (g,p),q in d.groupby(['wg','pb']):
        n=q[q.s.abs()<30]
        if len(n)<600: continue
        off=n.groupby('b').y.median(); yy=q.y-q.b.map(off); nn=n.index; k=np.ones(len(n),bool); A=X(n)
        for _ in range(5): c=np.linalg.lstsq(A[k],yy[nn][k],rcond=None)[0]; r=yy[nn]-A@c; s=1.48*np.median(r.abs()); k=(r.abs()<3*s).to_numpy()
        d.loc[q.index,'r']=yy-X(q)@c
    d=d[d.r.abs()<3]; Z0=14.22 if a in 'AC' else -12.42; T=(d.tw-d.otw-Z0) if a=='A' else (d.otw-d.tw-Z0)   # D: pair B-D => tw_B - tw_D
    sg={'A':1,'C':-1,'D':-1}[a]; cr=(d.owmv>20)&((T.abs()-2.25).abs()<2); out=cr&(T*sg>.8); inn=cr&(T*sg<-.8); near=d.s.abs()<30; far=d.s.abs()>60; sing=far&(d.owmv<8)
    # match the far/near reference in energy: use the crossers themselves as outward template
    m=lambda k:(d.r[k].mean(),d.r[k].std()/max(k.sum(),1)**.5,k.sum()); I,Ou,N,F=map(m,(inn&far,out&far,near,sing)); den=N[0]-I[0]; den2=Ou[0]-I[0]
    f=(N[0]-F[0])/den; f2=(Ou[0]-F[0])/den2; e=np.hypot(F[1],N[1])/abs(den); e=np.hypot(e,f*I[1]/den); e2=np.hypot(np.hypot(F[1],Ou[1]*(1-f2)),I[1]*f2)/abs(den2)
    print(a,'near %.3f+-%.3f (n %d) | exit crossers %.3f+-%.3f (n %d) | entry crossers %.3f+-%.3f (n %d) | single far %.3f+-%.3f (n %d) width %.2f'%(N+Ou+I+F+(d.r[near].std(),)),'-> inward share %.3f+-%.3f (outward ref = near), %.3f+-%.3f (outward ref = exit crossers)'%(f,e,f2,e2)); row=dict(arm=a,near=N[0],exit=Ou[0],entry=I[0],n_entry=I[2],far=F[0],n_far=F[2],inw=f,e=e,inw2=f2,e2=e2)
    for nm,k in (('60-100',d.s.abs().between(60,100)),('100-160',d.s.abs().between(100,160)),('>160',d.s.abs()>160),('ms 25-40',far&(d.ms<40)),('ms 40-74',far&(d.ms>40)),('even',far&((d.run//2)%2==0)),('odd',far&((d.run//2)%2==1))):
        F=m(k&sing); row[nm]=(N[0]-F[0])/den; print('     ',nm,'n',F[2],'inward %.3f+-%.3f'%((N[0]-F[0])/den,F[1]/abs(den)))
    O.append(row); d[['tag','event_id','r']].to_parquet(f'cache/dir_{a}.parquet')
pd.DataFrame(O).round(4).to_csv('dirn.csv',index=False)
