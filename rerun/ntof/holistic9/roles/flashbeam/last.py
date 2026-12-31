"""last.py -- one common slope for the gain memory (A, C, D), corrected run charges, lead ratio. -> run_final.csv, lead.json, fig1_flash_runs.png"""
import json,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
T=pd.read_csv('templ.csv'); lead=pd.Timestamp('2026-08-04 06:45').timestamp(); L=[]; J={}
D={a:pd.read_csv(f'sub_{a}.csv').merge(T[T.det==a].drop(columns=['det','run']).assign(rn=T.run),on=['rn','subrun']) for a in 'ABCD'}
for a,s in D.items(): s['y']=np.log(s.qt.where(s.qt>0)); s['x']=s.g+s.P; s['w']=1/np.hypot(s.et/s.qt,.03); s.drop(s[~(s.et/s.qt<.2)|s.y.isna()].index,inplace=True)
def sl(DD):
    n=d=0
    for a in 'ACD': s=DD[a]; w=s.w**2; x=s.x-np.average(s.x,weights=w); y=s.y-np.average(s.y,weights=w); n+=(w*x*y).sum(); d+=(w*x*x).sum()
    return n/d
rng=np.random.default_rng(4); K=sl(D); RUN=sorted(set(D['A'].rn)|set(D['C'].rn)|set(D['D'].rn)); IX={a:dict(tuple(s.groupby('rn'))) for a,s in D.items()}
def comb(DD,k,win=None):
    v=[]
    for a in 'ABCD':
        s=DD[a]; s=s if win is None else s[abs(s.t_start-lead)<win*86400]; z=s.y-k*s.x; p=s.t_start>lead; v.append(np.median(z[p])-np.median(z[~p]))
    return v
B=[]
for _ in range(200):
    r=rng.choice(RUN,len(RUN)); DD={a:pd.concat([IX[a][q] for q in r if q in IX[a]]) for a in D}; k=sl(DD); B.append([k,*comb(DD,0),*comb(DD,k),*comb(DD,k,4)])
B=np.nanstd(B,0); J['slope']=[K,B[0]]
for j,(n,k,w) in enumerate((('raw',0,None),('corrected',K,None),('corrected, +-4 days',K,4))):
    v=np.array(comb(D,k,w)); e=B[1+4*j:5+4*j]; q=v[[0,2,3]]; J[n]=dict(ABCD=np.exp(v).round(3).tolist(),err=e.round(3).tolist(),mean4=float(np.exp(v.mean())),err4=float(np.hypot(np.sqrt((e**2).sum())/4,v.std(ddof=1)/2)))
for a,s in D.items():
    s['z']=s.y-K*s.x; r=s.groupby('rn').agg(t=('mid','mean'),n=('y','size'),old=('q_per_1e12p_nc','median'),new=('qt','median'),z=('z','median'),x=('x','median')).reset_index(); r['cor']=np.exp(r.z-r.z.median()); r['det']=a
    J['run rms '+a]=[float(np.std(np.log(r.old))),float(np.std(np.log(r.new))),float(np.std(r.z))]; J['median '+a]=[float(s.q_per_1e12p_nc.median()),float(s.qt.median())]; L.append(r)
R=pd.concat(L); R.to_csv('run_final.csv',index=False); json.dump(J,open('lead.json','w'),indent=1)
for k,v in J.items(): print(k,np.round(v,3) if isinstance(v,list) else {a:np.round(b,3) for a,b in v.items()})
h=[120,122,126,128,130,132,135,139,141,143,145]; print((100*(R[R.rn.isin(h)].pivot(index='rn',columns='det',values='cor')-1)).round(0).T.to_string())
f,A=plt.subplots(3,1,figsize=(9,7),sharex=True); C=dict(A='#2a6fbb',C='#c8641e',D='#4a9a4a')
for ax,a in zip(A,'ACD'):
    r=R[R.det==a]; d=(r.t-1785535200)/86400+1; ax.plot(d,r.old/r.old.median(),'o',mfc='none',c='.55',ms=5,label='charge as quoted until now'); ax.plot(d,r.cor,'o',c=C[a],ms=5,label='quiet base line and gain memory'); ax.axhline(1,c='.7',lw=.8); ax.axvline((lead-1785535200)/86400+1,c='k',ls=':',lw=1); ax.set_ylabel(f'chamber {a}\ncharge / median'); ax.set_ylim(.75,1.35)
A[0].legend(fontsize=8,loc='upper left'); A[0].text((lead-1785535200)/86400+1.05,1.29,'shielding removed',fontsize=8); A[2].set_xlabel('day of August 2026 (local time; 0 = 31 July)'); f.tight_layout(); f.savefig('fig1_flash_runs.png',dpi=140)
