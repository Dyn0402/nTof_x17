"""when were the walls off, from the pulses per bunch of every July-August n_TOF run"""
import numpy as np,glob,re,pandas as pd
R=[];I=[];AB=[]
for f in sorted(glob.glob('wa/w_224*.npz')):
    r=int(re.findall(r'w_(\d+)',f)[0]); z=np.load(f)
    if 'WALA' not in z.files or 'P_BunchNumber' not in z.files: R.append(dict(run=r,note='no wall tree or no pulse list')); continue
    b=z['P_BunchNumber'].astype(int); p=z['P_PulseIntensity'].astype(float); t=z['P_psTime'].astype(float); o=np.argsort(b); b,p,t=b[o],p[o],t[o]; u=np.r_[True,np.diff(b)>0]; b,p,t=b[u],p[u],t[u]
    c=np.pad(z['WALA'],(0,max(0,b.max()+1-len(z['WALA']))))[b]; beam=p>1e12
    if beam.sum()<20: R.append(dict(run=r,bunches=len(b),beam=int(beam.sum()),wall_per_bunch=c.mean(),note='beam off')); continue
    y=c/p*7e12; ref=np.quantile(y[beam],.9); AB.append((r,ref)); off=beam&(y<.2*np.median([ref,8000 if ref<800 else ref]))
    R.append(dict(run=r,bunches=len(b),beam=int(beam.sum()),p=p[beam].sum(),p_off=p[off].sum(),n_off=int(off.sum()),ref=ref,med=np.median(y[beam]),lo=np.quantile(y[beam],.01),y_off=np.median(y[off]) if off.any() else np.nan))
    if off.any():   # intervals of consecutive beam bunches
        i=np.flatnonzero(beam); s=off[i]; e=np.flatnonzero(np.diff(np.r_[0,s.astype(int),0])); T=lambda x:pd.Timestamp(int(x)) .strftime('%d.%m %H:%M:%S') if x>1e17 else '?'
        for a,z1 in zip(e[::2],e[1::2]): I.append(dict(run=r,b0=b[i[a]],b1=b[i[z1-1]],n=z1-a,utc0=T(t[i[a]]),utc1=T(t[i[z1-1]]),p=p[i[a:z1]].sum()))
d=pd.DataFrame(R); I=pd.DataFrame(I); d.to_csv('walls_off_runs.csv',index=False); I.to_csv('walls_off_intervals.csv',index=False)
print('runs',len(d),'with beam',d.p.notna().sum(),'protons %.4g off %.4g = %.2f %%'%(d.p.sum(),d.p_off.sum(),100*d.p_off.sum()/d.p.sum()),d.note.value_counts().to_dict())
q=d[d.n_off>0]; print(q[['run','beam','n_off','p','p_off','ref','y_off']].assign(share=(q.p_off/q.p).round(3)).round(1).to_string(index=False))
print(I[I.n>5].to_string(index=False)); print('short (<=5)',len(I[I.n<=5]),I[I.n<=5].p.sum())
print('beam-off/none runs in 224396-224545:',d[d.note.notna()&d.run.between(224396,224545)][['run','bunches','wall_per_bunch','note']].to_string(index=False)); print('ref range',d.ref.quantile([0,.05,.5,.95,1]).round(0).tolist())
