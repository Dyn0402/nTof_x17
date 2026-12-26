"""chi2corner.py -- (1) median ln(chi2/dof) against ln(charge) per chamber and view (late, own trigger); (2) scan for false-track corners: 6 mm cells where the own wall is silent and the rate is high against the neighbours. Even sub-runs find, odd sub-runs confirm."""
import pandas as pd,numpy as np,glob
from scipy import ndimage as nd
C=['key','arm','x_local','y_local','x_q_sum','y_q_sum','chi2dof_x','chi2dof_y','t_since_flash_ns','own','low_charge','q_total','dca_source_mm','has_flags']
K=sorted(glob.glob('cache/late/*stat*.parquet')); L=[]
for i,f in enumerate(K):
    d=pd.read_parquet(f,columns=C,filters=[('t_since_flash_ns','>=',25e6)]).astype({'arm':str,'key':str}); d['odd']=i%2==1; L.append(d)
D=pd.concat(L,ignore_index=True); D['run']=D.key.str.split('_').str[1].astype(int); R=[]
for a in 'ABCD':
    d=D[(D.arm==a)&D.own&~D.low_charge&(D.t_since_flash_ns>=26e6)]
    for v in 'xy':
        z=pd.DataFrame(dict(q=np.log(d[v+'_q_sum'].clip(lower=100)),l=np.log(d['chi2dof_'+v].where(d['chi2dof_'+v]>0)),odd=d.odd)).dropna()
        if a!='B':
            g=z.groupby((z.q/.1).round()*.1).l.agg(['median','size']); g=g[g['size']>=100]; ge=z[~z.odd].groupby((z.q/.1).round()*.1).l.median().reindex(g.index); R+= [dict(arm=a,view=v,lnq=k,ln_med=r['median'],n=int(r['size'])) for k,r in g.iterrows()]; e=z[z.odd]; x=e.l-np.interp(e.q,g.index,ge.ffill().bfill()); print(a,v,'odd half: median excess %.3f, s68 %.3f, above 1.5: %.4f'%(x.median(),(x.quantile(.84)-x.quantile(.16))/2,(x>1.5).mean()))
pd.DataFrame(R).to_csv('cal/chi2_ref.csv',index=False)
B=6.; n=int(400/B)+1; out=[]
for a in 'ABCD':
    for grp,sel in (('all',lambda d:d.run>0),('<=132',lambda d:d.run<=132),('>132',lambda d:d.run>132)):
        H={}
        for o in (False,True):
            d=D[(D.arm==a)&(D.odd==o)&D.has_flags&sel(D)]; i=((d.x_local+200)//B).clip(0,n-1).astype(int); j=((d.y_local+200)//B).clip(0,n-1).astype(int); N=np.zeros((n,n)); W=N.copy(); np.add.at(N,(i,j),1); np.add.at(W,(i,j),d.own); H[o]=(N,W)
        N,W=H[False]; med=nd.median_filter(N,9); w0=W.sum()/N.sum(); hot=(N>60)&(N>3*(med+3))&(W/np.maximum(N,1)<.75*w0); N2,W2=H[True]
        for i,j in zip(*np.nonzero(hot)): out.append(dict(arm=a,runs=grp,x0=-200+i*B,y0=-200+j*B,n=int(N[i,j]),neigh=med[i,j],own=W[i,j]/N[i,j],n_odd=int(N2[i,j]),neigh_odd=nd.median_filter(N2,9)[i,j],own_odd=W2[i,j]/max(N2[i,j],1),own_all=w0))
O=pd.DataFrame(out); pd.set_option('display.width',200); print(O.round(3).to_string()); O.to_csv('corner_scan.csv',index=False)
