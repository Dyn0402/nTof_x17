import numpy as np,pandas as pd,matplotlib.pyplot as plt
S=pd.read_csv('sparks.csv'); H=pd.read_parquet('cache/hv.parquet',columns=['t','run','B_d_v0','B_d_vmon','B_r_imon','B_r_vmon'])
c=pd.read_parquet('cache/b.parquet',columns=['run','cos','t','x_w','y_w','x_q_sum']); c=c[c.cos&c.t.notna()]
R=[89,103,105,119,138,151,153,155,149,133]; f,ax=plt.subplots(len(R),1,figsize=(13,22))
for a,r in zip(ax,R):
    g=c[c.run==r].sort_values('t'); t0=g.t.min(); m=(g.t-t0).to_numpy()/60; e=np.arange(0,min(m.max(),340)+2,2.); k=np.digitize(m,e)-1
    y=np.array([np.quantile(abs(g.y_w.to_numpy()[k==j]),.68)*1000 if (k==j).sum()>15 else np.nan for j in range(len(e)-1)]); n=np.histogram(m,e)[0]
    a.plot(e[:-1]+1,y,'.-',label='w68 y'); a.plot(e[:-1]+1,n/8,'-',lw=.7,color='grey',label='tracks per 2 min /8'); a.set_ylim(0,25); a.set_ylabel(f'run {r}')
    for _,s in S[(S.run==r)].iterrows(): a.axvline((s.t-t0)/60,color='k' if s.dip>3 else 'g',lw=.8,ls='-' if s.dip>3 else ':')
    h=H[H.run==r]; a.plot((h.t-t0)[::20]/60,(h.B_r_imon[::20]-2)*5,'r,',alpha=.5); a.set_xlim(0,e[-1])
ax[0].legend(); f.tight_layout(); f.savefig('cos1.png',dpi=60)
