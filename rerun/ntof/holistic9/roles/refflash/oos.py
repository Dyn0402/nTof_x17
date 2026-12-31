"""oos.py -- (d) out of sample: slope from chamber(s) or period not used; the 2-5 August excess before and after it"""
import io,contextlib,numpy as np,pandas as pd
with contextlib.redirect_stdout(io.StringIO()): exec(open('lead.py').read())
t=lambda m,d:pd.Timestamp(f'2026-{m:02d}-{d:02d}').timestamp()
for lab,a0,a1 in(('2-5 Aug',t(8,2),t(8,5)+86400),):
    far=lambda s:(s.t_start<a0)|(s.t_start>a1); k=sl(far); print('slope without 2-5 Aug %.2f'%k)
    for a in 'ABCD':
        s=D[a]; m=~far(s); o=[np.exp(np.median((s.y-q*s.x)[m])-np.median((s.y-q*s.x)[~m])) for q in(0,1,k)]; old=np.log(s.q_per_1e12p_nc); print(a,'excess 2-5 Aug: old base %.3f'%np.exp(np.median(old[m])-np.median(old[~m])),'new base %.3f slope 1 %.3f slope out-of-sample %.3f'%tuple(o),'n',m.sum(),(~m).sum())
    for a in 'ACD':
        s=D[a]; r=s.groupby('rn').agg(y=('y','median'),x=('x','median'),t=('t_start','mean')); m=(r.t>=a0)&(r.t<=a1); f=lambda k:r.y-k*r.x-np.median((r.y-k*r.x)[~m]); print(a,'runs 2-5 Aug max %.2f -> %.2f; rms %.3f -> %.3f'%(np.exp(f(0)[m].max()),np.exp(f(k)[m].max()),np.sqrt((f(0)[m]**2).mean()),np.sqrt((f(k)[m]**2).mean())))
