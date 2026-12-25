import pandas as pd,numpy as np,matplotlib.pyplot as plt
t=pd.read_parquet('cache/t2_tag.parquet').dropna(subset=['tag']); t=t[t.den>=300].copy(); t['e']=t.own_ev/t.den; t['int']=t.trg/t.nb
P=t.pivot(index='tag',columns='arm',values='e'); I=t.groupby('tag').int.first(); run=t.groupby('tag').run.first()
print(P.loc[[i for i in P.index if i.startswith('260810_04H59')]].round(3))
z=P.dropna(); print('corr of track fraction between arms\n',z.corr().round(2)); print('corr with late triggers per bunch',{a:round(np.corrcoef(z[a],I[z.index])[0,1],2) for a in 'ABCD'})
b=pd.qcut(I[z.index],8); print(z.groupby(b.values,observed=True).mean().round(3))
f,ax=plt.subplots(figsize=(9,4)); g=t[(t.arm=='B')&t.run.isin([116])].sort_values('tag'); ax.plot(np.arange(len(g)),g.e,'.-',lw=.5,ms=3); ax.set_xlabel('acquisition number in run_116 (~5 min each)'); ax.set_ylabel('B track fraction, >= 25 ms'); f.tight_layout(); f.savefig('fig_B_run116.png',dpi=90)
e=g.e.to_numpy(); print(np.round(e[:80],2)); ac=[np.corrcoef(e[:-k],e[k:])[0,1] for k in range(1,25)]; print('autocorr',np.round(ac,2))
