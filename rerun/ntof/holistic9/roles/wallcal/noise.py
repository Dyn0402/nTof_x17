"""is a low noise of the walls a mixture of bunches with the walls at the electronics floor and normal ones?"""
import numpy as np,re,pandas as pd
from ntof_sipm_aging.common import SUMMARIES
R=[]
for f in sorted(SUMMARIES.glob('summary_*.npz')):
    r=int(re.findall(r'\d+',f.stem)[0]); z=np.load(f)
    if 'noise_mV' not in z.files or not len(z['bunch']) or r<224370: continue
    ch=z['channels']; N=z['noise_mV']; iw=[[i for i,(d,c) in enumerate(ch) if d==a] for a in range(4)]; fl=np.nanmedian(N[:,[i for i,(d,c) in enumerate(ch) if 4<=d<8]],1); x=np.stack([np.nanmean(N[:,i]**2,1) for i in iw],1)-fl[:,None]**2
    tot=x.sum(1); on=np.nanquantile(tot,.95); off=tot<.35*on if on>.3 else tot<.3; te=z['t_edges_us']; k=(te[:-1]>=1e4); m=z['mean'][:,:,k].mean(2)[:,sum(iw,[])].mean(1); ok=np.isfinite(tot)
    R.append(dict(run=r,n=int(ok.sum()),off=int((off&ok).sum()),wall_sum_on=np.median(tot[~off&ok]) if (~off&ok).any() else np.nan,wall_sum_off=np.median(tot[off&ok]) if (off&ok).any() else np.nan,tailmean_on=np.nanmean(m[~off&ok]) if (~off&ok).any() else np.nan,tailmean_off=np.nanmean(m[off&ok]) if (off&ok).any() else np.nan,switches=int(np.abs(np.diff(off[ok].astype(int))).sum()),**{f'on_{a}':np.nanmedian(x[~off,j]) if (~off).any() else np.nan for j,a in enumerate('ABCD')}))
d=pd.DataFrame(R); d.to_csv('noise_runs.csv',index=False); print(len(d)); print(d[(d.off>0)&(d.run>224390)].round(3).to_string(index=False)); print(d[d.run.isin([224402,224407,224531,224534])].round(3).to_string(index=False))
