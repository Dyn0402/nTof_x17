"""rest.py -- composition and statistics of 'rest' in the distance figure, and origin of the heavy lone events"""
import pandas as pd,numpy as np,json
W='/media/ucla/work/ntof_pass2/'; BF=np.array([0,24,40,60,80,120,180,400.])
D=pd.read_parquet(W+'holistic/close/pairb_digi.parquet')
for a in 'AC':
    o=pd.read_parquet(W+f'holistic2/geant/dig/old_events_{a}.parquet'); print(a,o.columns.tolist() if a=='A' else ''); z=o[o.kind.isin(['near','lone_p','lone_r','lone'])&o.keep]
    for k,g in z.groupby('kind'): print('  ',k,len(g),'sampled',(o.kind==k).sum(),'share of wt %.3f'%(g.wt.sum()/z.wt.sum()),np.histogram(g.s_found,BF)[0].tolist())
    h=np.histogram(z.s_found,BF,weights=z.wt)[0]; h2=np.histogram(z.s_found,BF,weights=z.wt**2)[0]; print('   per bin share',(h/h.sum()).round(3).tolist(),'rel err',(h2**.5/np.maximum(h,1e-9)).round(2).tolist(),'n_eff',round(z.wt.sum()**2/(z.wt**2).sum(),1))
    # deposits of the lone_p events with a second track
    q=D[(D.arm==a)&(D.kind=='lone_p')]; s=pd.read_parquet(W+f'holistic/digi/steps_{a}.parquet'); s=s[s.key.isin(q.key)]
    for r in q.itertuples():
        g=s[s.key==r.key].groupby('trackID').agg(e=('edep','sum'),u=('u','mean'),v=('v','mean'),w0=('w','min'),w1=('w','max'),n=('u','size')).query('e>800'); print('   key',r.key,'fm %.2f s %.0f wt %.1f |'%(r.fm,r.s,r.wt),'; '.join('%d: %.1f keV (%.0f,%.0f) w %.0f-%.0f'%(i,x.e/1e3,x.u,x.v,x.w0,x.w1) for i,x in g.iterrows()))
