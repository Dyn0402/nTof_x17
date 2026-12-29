"""delay2.py -- as delay.py with the size of Geant4's hard pulses free (k, one per target): does the prompt, flat shape survive? -> delay2.csv"""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('delay.py').read().split("R=pd.DataFrame(R); R['sum']")[0])
def fit(p,s,L=1,pr=None):
    f=lambda x:z[f'{L}_{p}_{x}'].sum(0); g=f('g'); y=f('d')-f('e'); V=np.diag(f('v')+(.05*g)**2+(.2*f('e'))**2)+np.outer(f('dg'),f('dg')); I=np.linalg.inv(V); X=np.c_[s/s.sum(),g]; F=X.T@I@X; b=X.T@I@y
    if pr: F[1,1]+=1/pr**2; b[1]+=1/pr**2
    q=np.linalg.solve(F,b); r=y-X@q; return r@I@r+(((q[1]-1)/pr)**2 if pr else 0),q[0],q[1]
q=pd.read_parquet('tal.parquet'); q=q[q.tb.between(24,36)&(q.kind==1)]; ed=10**((np.arange(25,37)-1)/8.)/1e3
def sh(x): x=x.groupby('tb').w.sum().reindex(range(25,36)).fillna(0).to_numpy(); return np.diff(np.interp(np.log(T),np.log(ed),np.r_[0,np.cumsum(x)]))
O=[]
for L in(1,0):
    for pr in(None,.1):
        for n_,s in [(f'flat, tau {x}',shape(0,x)) for x in(0,.2,.5,1,2)]+[(f'flat, flight {x} m',shape(0,0,x)) for x in(2,3,5)]+[('1/v, prompt',shape(1,0)),('hall iron, Geant4',None),('nothing',None)]:
            r=dict(lead=L,k_error='free' if pr is None else pr,src=n_)
            for p in P:
                ss=sh(q[(q.per==p)&q.tag.isin(['iron','concrete'])&(q.Z==26)]) if n_.startswith('hall') else s
                if n_=='nothing': ss=np.r_[np.zeros(8),1e-9]+1e-12
                c,a,k=fit(p,ss,L,pr); r.update({p:c,p+'_A':a,p+'_k':k})
            O.append(r)
O=pd.DataFrame(O); O['sum']=O[list(P)].sum(axis=1); O.to_csv('delay2.csv',index=False); print(O.round(2).to_string())
