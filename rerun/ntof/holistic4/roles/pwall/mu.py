"""mu.py -- beam-off trees: tag = wall and plastic of arm X above the edges; opposite plastic > 3 MeV within +-25 ns; probe = wall of the opposite arm within +-40 ns: any group sum above edge / half / any. Time zero of each tree pair from the data. -> mu.csv, mu_ev.parquet"""
import glob,numpy as np,pandas as pd,uproot,scint_cal as SC
MV=.0306; O=[]
def near(ks,mv,x,W):
    lo=np.searchsorted(ks,x-W); hi=np.searchsorted(ks,x+W); o=np.zeros(len(x)); t=np.full(len(x),np.nan)
    for n in range(4): ok=lo+n<hi; j=np.minimum(lo+n,len(ks)-1); b=ok&(mv[j]>o); o[b]=mv[j][b]; t[b]=(ks[j]-x)[b]
    return o,t
for f in sorted(glob.glob('/media/dylan/data/x17/beam_july/ntof_data/run*.parts/*.root')):
    u=uproot.open(f); T={}
    for a in 'ABCD':
        for d in('WAL','PSS'):
            x=u[d+a].arrays(['BunchNumber','detn','tof','amp'],library='np'); k=x['BunchNumber'].astype(float)*1e9+x['tof']; o=np.argsort(k)
            for n in np.unique(x['detn']): m=x['detn'][o]==n; T[d+a,int(n)]=(k[o][m],x['amp'][o][m]*MV)
    for X,Y in('AC','CA','BD','DB'):
        for by in(1,2):
            ky,my=T['PSS'+Y,by]; E=SC.plastic_MeV(my,f'{Y}{by}')[0]; s=(E>2)|(E<0); ky,E=ky[s],E[s]
            eo=near(*T['PSS'+Y,3-by],ky,40)[0]; eo=SC.plastic_MeV(eo,f'{Y}{3-by}')[0]
            px=np.stack([near(*T['PSS'+X,b],ky,60)[0]/SC.edge(f'{X}{b}') for b in(1,2)],1).max(1); tx=near(*T['PSS'+X,1],ky,60)[1]; tx=np.where(np.isnan(tx),near(*T['PSS'+X,2],ky,60)[1],tx)
            def wall(Z,sh=0.): return np.stack([(lambda p,q:np.where((p>0)&(q>0),p+q,0)/SC.edge(f'W{Z}{g+1}'))(near(*T['WAL'+Z,2*g+1],ky+sh,50)[0],near(*T['WAL'+Z,2*g+2],ky+sh,50)[0]) for g in range(4)],1)
            wx=wall(X); wy=wall(Y); wa=wall(Y,2000.); k=(px>.5)
            O.append(pd.DataFrame(dict(run=f.split('run')[-1][:6],X=X,Y=Y,bar=by,E=E[k],Eo=eo[k],px=px[k],wx=wx.max(1)[k],wy=wy.max(1)[k],gy=wy.argmax(1)[k],gx=wx.argmax(1)[k],wacc=wa.max(1)[k],dt=tx[k])))
    print(f[-30:],flush=True)
d=pd.concat(O); d.to_parquet('mu_ev.parquet',index=False)
t=d[(d.px>1)&(d.wx>1)&((d.E>3)|(d.E<0))&(d.Eo<=np.abs(d.E))]; R=[]
for (X,Y),q in list(t.groupby(['X','Y']))+[(('all',''),t)]:
    n=len(q); R.append(dict(tag=X,probe=Y,n=n,edge=(q.wy>1).mean(),half=(q.wy>.5).mean(),any=(q.wy>0).mean(),acc=(q.wacc>1).mean(),e=((q.wy<=1).sum()+.5)**.5/n))
    z=q[(q.E>3)&(q.E<9)]; R[-1].update(n39=len(z),edge39=(z.wy>1).mean())
R=pd.DataFrame(R); R.to_csv('mu.csv',index=False); print(R.round(4).to_string())
