from lib import *
S=[]; 
for cos in (True,False):
    d=load(cos)
    d=d[(d.since>90)&(d.next>90)] if cos else d[d.t_since_flash_ns<9e7]
    d=norm(d)
    if cos: 
        c=d[d.arm.isin(['A','C'])].groupby(['tag','event_id']).arm.transform('nunique'); d['ac']=False; d.loc[c.index,'ac']=c.values==2
    else: d['ac']=False
    d['r']=(d.rx+d.ry)/2
    for v in 'xy':
        tot=d[f'{v}_n']+d[f'{v}_m']+d[f'{v}_f']
        for z in 'nmf': d[v+z]=(d[f'{v}_{z}']/tot.where(tot>0))
    d['b']=(d.u//900).astype(int)
    g=d.groupby(['arm','b']); o=g.agg(u=('u','mean'),n=('u','size'),r=('r','median'),rx=('rx','median'),ry=('ry','median'),q10=('r',lambda x:x.quantile(.1)),q90=('r',lambda x:x.quantile(.9)),nx=('x_n_strips','mean'),ny=('y_n_strips','mean'),u50x=('x_q_u50','median'),u50y=('y_q_u50','median'),uex=('x_q_uend','mean'),uey=('y_q_uend','mean'),fx=('xf','mean'),fy=('yf','mean'),nex=('xn','mean'),ney=('yn','mean'),sat=('x_n_sat_strips',lambda x:(x>0).mean()),lat=('since','median')).reset_index()
    s=d.groupby('arm').r.agg(lambda x:(x.quantile(.84)-x.quantile(.16))/2); o['e']=np.hypot(1.25*o.arm.map(s)/np.sqrt(o.n),.01)
    if cos:
        for nm,k in (('ac',d.ac),('nac',~d.ac)): m=d[k].groupby(['arm','b']).r.agg(['median','size']); m.columns=['r_'+nm,'n_'+nm]; o=o.merge(m,left_on=['arm','b'],right_index=True,how='left')
        o['s']=o.arm.map(s)
    else:
        q=np.log(d.q_rel.astype(float).where(d.q_rel>0)); d['qr']=q; o=o.merge(d.groupby(['arm','b']).qr.median(),left_on=['arm','b'],right_index=True)
    o['cos']=cos; S.append(o)
    if not cos: d[['arm','run','u','since','rx','ry','r','x_p0','y_p0','intensity_e10','t_since_flash_ns','P']].to_parquet('late.parquet')
    else: d[['arm','run','u','since','rx','ry','r','x_p0','y_p0','ac','P']].to_parquet('mu.parquet')
S=pd.concat(S); S=S[S.n>=60]; S.to_csv('series.csv',index=False); print(S.groupby(['cos','arm']).agg(b=('n','size'),n=('n','median'),e=('e','median')))
