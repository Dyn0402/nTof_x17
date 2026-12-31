"""lead.py -- (d) is the shielding ratio blind to the fitted gain slope? Uses last.py's inputs (sub_*.csv, templ.csv)"""
import numpy as np,pandas as pd
W='../flashbeam/'; T=pd.read_csv(W+'templ.csv'); lead=pd.Timestamp('2026-08-04 06:45').timestamp(); print('lead time used',lead); D={}
for a in 'ABCD':
    s=pd.read_csv(W+f'sub_{a}.csv').merge(T[T.det==a].drop(columns=['det','run']).assign(rn=T.run),on=['rn','subrun']); s['y']=np.log(s.qt.where(s.qt>0)); s['x']=s.g+s.P; s['w']=1/np.hypot(s.et/s.qt,.03); D[a]=s[(s.et/s.qt<.2)&s.y.notna()].copy(); D[a]['p']=D[a].t_start>lead
def sl(f,by=False):
    n=d=0
    for a in 'ACD':
        s=D[a]; s=s[f(s)]
        for _,q in (s.groupby('p') if by else [(0,s)]):
            w=q.w**2; x=q.x-np.average(q.x,weights=w); y=q.y-np.average(q.y,weights=w); n+=(w*x*y).sum(); d+=(w*x*x).sum()
    return n/d
A=lambda s:s.p|~s.p
K=dict(zero=0,one=1.,all=sl(A),before=sl(lambda s:~s.p),after=sl(lambda s:s.p),free_step=sl(A,True))
RUN=sorted(set().union(*[set(D[a].rn) for a in 'ACD'])); rng=np.random.default_rng(1)
def ratio(k,win=None,ab='ABCD',DD=None):
    v=[]
    for a in ab:
        s=(DD or D)[a]; s=s if win is None else s[abs(s.t_start-lead)<win*86400]; z=s.y-k*s.x; v.append(np.median(z[s.p])-np.median(z[~s.p]))
    return np.array(v)
for n,k in K.items(): print(f'{n:10s} slope {k:5.2f}','all days',np.exp(ratio(k)).round(3),'mean %.3f'%np.exp(ratio(k).mean()),'| +-4 d mean %.3f'%np.exp(ratio(k,4).mean()),'| +-2 d %.3f'%np.exp(ratio(k,2).mean()))
print('mean gain term after-before',[round(float(np.median(D[a].x[D[a].p])-np.median(D[a].x[~D[a].p])),3) for a in 'ABCD'])
# fit with free step: slope per chamber
for a in 'ACD':
    s=D[a]; print(a,'slope with step %.2f'%np.polyfit(s.x-s.groupby('p').x.transform('mean'),s.y-s.groupby('p').y.transform('mean'),1,w=s.w)[0])
# control: gain-free placebo steps at other dates
z=[]
for d in np.arange(-6,6.1,1):
    if abs(d)<1.5: continue
    v=[]
    for a in 'ABCD':
        s=D[a]; t0=lead+d*86400; q=s.y-K['all']*s.x; m=abs(s.t_start-t0)<4*86400; p=s.t_start>t0; 
        if (m&p).sum()>8 and (m&~p).sum()>8: v.append(np.median(q[m&p])-np.median(q[m&~p]))
    if len(v)==4: z.append((d,np.exp(np.mean(v)).round(3)))
print('placebo steps (days from the real one, ratio)',z)
