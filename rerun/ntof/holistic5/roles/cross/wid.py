"""wid.py -- check without adjustment: widths of distance and kink (20-60 mm, muon angle errors only, s=0) with the corrected crossing sample. -> wid.csv"""
import sys; from okw import *; from wts import *; import json
S=pd.read_parquet('cache/sim.parquet'); c=json.load(open('cache/clsw.json')); r=c['r12']; pg=np.array(c['p1']); FR=(.62,.265,1-r/(r+pg.sum())); J=S.copy(); J['h']=1.; M=mc(J); ok=sel(M); O=[]
part=S.part.to_numpy()
def add(n,w,k=None):
    m=ok if k is None else ok&k[M.k]; z=M[m]; u=w[M.k][m]; a=st(z,u); q=np.bincount(z.k,u); ne=q.sum()**2/(q**2).sum(); g=np.random.default_rng(2); B=[]
    for _ in range(40): f=g.poisson(1,len(S)); B.append(st(z,u*f[z.k]))
    B=pd.DataFrame(B).std(); O.append(dict(sample=n,neff=ne,**a,**{x+'_e':B[x] for x in B.index}))
W0=weights(S,fr=FR); add('as used: aim box, late',S.w0.to_numpy(),part=='in'); add('all directions, late, births as used',S.w0.to_numpy()); add('all, flat, carbon, late',W0['26-76']); W1=weights(S,shares=c['p'],sharesg=c['p1'],fr=FR); add('all, flat, fitted classes, late',W1['26-76']); add('all, flat, fitted classes, 8-26 ms',W1['8-26'])
W2=weights(S,fr=FR); add('all, flat, carbon, 8-26 ms',W2['8-26'])
O=pd.DataFrame(O); d=pd.read_csv('../pairs3/ok.csv').iloc[:2][['sample','n','ox','oy','kx','ky','ox_e','oy_e','kx_e','ky_e']]; O=pd.concat([O,d.rename(columns=dict(n='neff'))]); 
L=d.iloc[1]; Ey=d.iloc[0]; O['chi2']=[sum((r[x]-(Ey if '8-26' in r['sample'] else L)[x])**2/(r[x+'_e']**2+(Ey if '8-26' in r['sample'] else L)[x+'_e']**2) for x in ('ox','oy','kx','ky')) for _,r in O.iterrows()]
O.to_csv('wid.csv',index=False); print(FR); print(O.round(2).to_string())
