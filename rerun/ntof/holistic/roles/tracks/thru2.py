import numpy as np,pandas as pd
M=pd.read_parquet('cache/thru.parquet'); M=M[M.col&~M.cosmic&(M.ms>=20)]
d=pd.read_parquet('cache/dt1.parquet').reset_index(drop=True); A,C=[d[d.arm==a].set_index(['tag','ev'])[['wt','wn','wa','pt','pa','run','sub']].add_suffix(a) for a in 'AC']
J=M.set_index(['tag','ev'])[['far','sA','ms','d_yA','d_zA']].join(A,how='inner').join(C,how='inner'); J['t']=J.wtA-J.wtC; J=J[J.t.abs()<25]
print('through-goers with both walls',len(J)); PA,PC=J.paA>1000,J.paC>1000
def st(z): 
    m=z.t.median(); q=z.t[(z.t-m).abs()<10]; return f'n {len(z)} mean {q.mean():+.2f} +- {q.std()/len(q)**.5:.2f} median {m:+.2f} s68 {(z.t.quantile(.84)-z.t.quantile(.16))/2:.2f}'
for n,k in (('all',J.far|True),('misses capsule > 40 mm',J.far)):
    print(n); print('   both plastics     ',st(J[k&PA&PC])); print('   only plastic A    ',st(J[k&PA&~PC])); print('   only plastic C    ',st(J[k&PC&~PA]))
print('plastic energies mV: only A fired',J[PA&~PC].paA.quantile([.16,.5,.84]).tolist(),' only C',J[PC&~PA].paC.quantile([.16,.5,.84]).tolist(),'both',J[PA&PC][['paA','paC']].median().tolist())
# cosmics-like (steep) control: muon goes down. d_y/d_z slope sign: y rises towards A if >0 -> muon enters at A
J['sl']=J.d_yA/J.d_zA; k=J.sl.abs()>.33; print('control, steep lines |slope|>0.33: enters at A',st(J[k&(J.sl>0)&PA&PC]),'| enters at C',st(J[k&(J.sl<0)&PA&PC]))
J.reset_index().to_parquet('cache/thru2.parquet')
