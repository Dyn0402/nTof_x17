"""truth.py -- strata of the 12B truth sample at the final per-bar / per-group edges (pairs/r2/q3.py), per chamber copy; events of arms A and C only (their drift-gas steps are local) -> truth_{A,C}.parquet
kinds: pair (>= 2 leptons >= 20 mm and inside |tan| 0.5), near (>= 2 leptons >= 20 mm), lone_r (lone, but another electron with 5-20 mm of gap), lone_p (all other lone)"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']
import q3; from q3 import *
O='/media/ucla/work/ntof_pass2/holistic/digi/'
F=sorted((W/'g4lib2/parts_b12').glob('*.parquet')); C=['event','arm','track','file','w_min','w_max','u0','v0','w0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV','plas_eV','wall_eV']
raw=pd.concat([(lambda d:d[(d.arm>=2)&(d.plas_bar_eV>1.5e6)&(d.wall_bar_eV>.2e6)])(pd.read_parquet(f,columns=C)) for f in F],ignore_index=True); raw['file']=raw.file.astype(str); raw['ext']=raw.w_max-raw.w_min
s=raw.sort_values('ext',ascending=False); s['r']=s.groupby(['file','event','arm']).cumcount(); e2=s[s.r==1].set_index(['file','event','arm']).ext
q=prep(raw)
for ch in 'AC':
    f=strata(q,ch); f['ext2']=e2.reindex(f.index).fillna(0); f['old']=(f.P>=3.2e6)&(f.Wl>=.285e6); f['kind']=np.where(f.kind=='lone',np.where(f.ext2>=5,'lone_r','lone_p'),f.kind)
    f.reset_index().to_parquet(O+f'truth_{ch}.parquet'); n=len(f); v=f.kind.value_counts(); print(ch,n,v.to_dict(),{k:round(100*x/n,3) for k,x in v.items()},'arms',f.index.get_level_values(2).value_counts().to_dict())
    print('   old common edges:',f[f.old].kind.value_counts(normalize=True).mul(100).round(3).to_dict())
    for lab,k in (('-1 sigma',dict(var=-1)),('+1 sigma',dict(var=1)),('swap',dict(swap=True))): g=strata(q,ch,**k); print('   ',lab,len(g),{x:round(100*y,3) for x,y in g.kind.value_counts(normalize=True).items()})
