"""fu_digi.py -- angle error of digitised and reconstructed single tracks, 12B electrons (geant dig/) and muons (second), same digitiser and reconstruction, A and C: reconstructed tan minus true tan at the entrance of the drift gap (first 1.5 mm) and minus the true chord. Best candidate per view = nearest p0. -> fu_digi.csv"""
import numpy as np,pandas as pd,glob,json; Q='/media/ucla/work/ntof_pass2/'; O=[]; FR={}
def cand(c): return json.loads(c) if isinstance(c,str) else (list(c) if c is not None else [])
def truth(x):
    x=x.sort_values(['key','trackID','w']); g=x.groupby(['key','trackID']); a=g.w.agg(['min','max']); a['L']=a['max']-a['min']; a=a[a.L>20].reset_index().sort_values('L',ascending=False); k=a.groupby('key').trackID.nunique(); a=a[a.key.isin(k[k==1].index)]; x=x.merge(a[['key','trackID','min','max']],on=['key','trackID'])
    f=lambda z,c:(z[c].iloc[-1]-z[c].iloc[0])/(z.w.iloc[-1]-z.w.iloc[0]); R=[]
    for k,z in x.groupby('key'):
        n=z[z.w<z['min']+1.5]
        if len(n)<2 or n.w.iloc[-1]-n.w.iloc[0]<.4: continue
        R.append(dict(key=k,u0=z.u.iloc[-1],v0=z.v.iloc[-1],eu=f(n,'u'),ev=f(n,'v'),cu=f(z,'u'),cv=f(z,'v')))
    return pd.DataFrame(R)
for kind in ('e','mu'):
    for a in 'AC':
        if kind=='e': s=pd.read_parquet(Q+f'holistic2/geant/dig/steps_{a}.parquet'); g=pd.concat([pd.read_parquet(f) for f in glob.glob(Q+f'holistic2/geant/dig/out/{a}_*.parquet')]); 
        else: s=pd.read_parquet(Q+f'holistic3/second/musteps_{a}.parquet'); g=pd.read_parquet(Q+f'holistic3/second/mudig_{a}.parquet')
        t=truth(s).set_index('key'); g=g[g.key.isin(t.index)&g.cand.notna()]; M=[]
        for pl,u in (('x','u'),('y','v')):                         # frame of the digitiser against the truth: sign and offset from the leading candidate
            c=[(z['p0'],t.loc[r.key,u+'0']) for r in g.itertuples() for z in cand(r.cand)[:40] if z['plane']==pl and z['rank']==0]; p,q=np.array(c).T; best=max(((np.histogram(q-sg*p,np.arange(-400,400,2.))[0].max(),sg) for sg in (1,-1))); sg=best[1]; h,e=np.histogram(q-sg*p,np.arange(-400,400,2.)); c0=e[h.argmax()]+1; w=q-sg*p; off=np.median(w[abs(w-c0)<4]); FR[a,pl]=(sg,off); print(kind,a,pl,'sign',sg,'offset %.2f'%off,'within 4 mm %.2f'%(abs(w-off)<4).mean())
        for r in g.itertuples():
            q=t.loc[r.key]; row=dict(key=r.key)
            for pl,u in (('x','u'),('y','v')):
                sgn,off=FR.get((a,pl),(1.,0.))
                c=[z for z in cand(r.cand) if z['plane']==pl]
                if c: b=min(c,key=lambda z:abs(sgn*z['p0']+off-q[u+'0'])); row.update({pl+'d':sgn*b['p0']+off-q[u+'0'],pl+'t':b['tan_theta'],pl+'e':q['e'+u],pl+'c':q['c'+u]})
            M.append(row)
        M=pd.DataFrame(M)
        for pl in 'xy':
            z=M[(M[pl+'d'].abs()<4)&(M[pl+'c'].abs()<.5)]; sg=np.sign(np.corrcoef(z[pl+'t'],z[pl+'c'])[0,1])
            for ref in 'ec':
                r=sg*z[pl+'t']-z[pl+ref]; p=np.polyfit(z[pl+'c'],r,1); r=r-np.polyval(p,z[pl+'c']); r=r-np.median(r); O.append(dict(kind=kind,arm=a,view=pl,ref=dict(e='entrance',c='chord')[ref],n=len(r),slope=p[0],core_mrad=1e3*1.4826*np.median(abs(r)),s68_mrad=1e3*np.percentile(abs(r),68),s95_mrad=1e3*np.percentile(abs(r),95)))
O=pd.DataFrame(O); O.to_csv('fu_digi.csv',index=False); print(O.round(3).to_string())
p=O[O.ref=='entrance'].pivot_table(index=['arm','view'],columns='kind',values='s68_mrad'); p['extra']=np.sqrt(np.maximum(p.e**2-p.mu**2,0)); print(p.round(1))
