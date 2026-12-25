"""Two-arm events in the emulated triggers at 40-76 ms, both arms above 0.9 x hardware edges (arm 1 above the full edge), plastic candidates within 40 ns.  Each unordered pair counted once.  Accidentals: arm 2 shifted by 1-3 us (5 shifts).  Cosmics: the same on the beam-off trees.  Simulation: topo.simE."""
from topo import *; from q2a import cal
def pairs(d):
    d['k']=d.bunch.to_numpy('f8')*1e8+d.key.to_numpy('f8'); O=[]; w=d[['arm','k','P','hw','Wm']]
    for s in (0,1000,1500,2000,2500,3000):
        for a in range(4):
            for b in range(a+1,4):
                x=w[w.arm==a].sort_values('k'); y=w[w.arm==b].sort_values('k'); ky=y.k.to_numpy(); xx=x.k.to_numpy()+s; j=np.clip(np.searchsorted(ky,xx),1,len(ky)-1); j=np.where(abs(ky[j]-xx)<abs(ky[j-1]-xx),j,j-1); m=(abs(ky[j]-xx)<40)&(x.hw.to_numpy()|y.hw.to_numpy()[j]); O.append(pd.DataFrame(dict(s=s>0,op=b-a==2,S=x.P.to_numpy()[m]+y.P.to_numpy()[j[m]])))
    return pd.concat(O)
def cut(d): return d[((d[['g0','g1','g2','g3']].max(axis=1).to_numpy()>=.9*WT[d.arm]))&((d[['p1','p2']].max(axis=1).to_numpy()>=.9*PT[d.arm]))]
O=[];NH=[0,0];N=0;NB=0;NQ=0
for F in sorted(glob.glob('trg3/*_224???.parquet')):
    if int(F[-14:-8])<224582: continue
    d=cal(pd.read_parquet(F)); d=cut(d[(d.ctl==0)&(d.t>=40)&(d.t<76)]).copy(); N+=d.hw.sum(); NB+=len(pd.read_parquet(F.replace('.parquet','_b.parquet'))); z=pairs(d); z['half']=len(O)%2; NH[len(O)%2]+=d.hw.sum(); O.append(z)
O=pd.concat(O); C=[]; nw=0
for F in sorted(glob.glob('trg3/off*')): pass
c=pd.concat([pd.read_parquet(f'trg/{r}.parquet').assign(run=r) for r in range(224678,224688)]); print(c.columns.tolist())
if 'ctl' in c: c=c[c.ctl==0]

for i in range(4): u,v=c[f'w{2*i+1}'],c[f'w{2*i+2}']; c[f'g{i}']=np.where((u>0)&(v>0),u+v,0)
CO=[]; nc=0
for r,x in c.groupby('run'): x=cut(cal(x.copy())).copy(); nc+=x.hw.sum(); CO.append(pairs(x))
CO=pd.concat(CO); sc=NB*36/(35355*80); Nn=N-nc*sc; e=np.r_[4:32:2]; print('own triggers',N,'cosmic share',nc*sc/N)
for op in(True,False):
    n=((~O.s)&(O.op==op)).sum(); ac=((O.s)&(O.op==op)).sum()/5; k=((~CO.s)&(CO.op==op)).sum()*sc; print('opposite' if op else 'adjacent',n,'acc %.1f cos %.1f -> %.3f+-%.3f %% of non-cosmic triggers'%(ac,k,100*(n-ac-k)/Nn,100*n**.5/Nn)); h=np.histogram(O.S[(~O.s)&(O.op==op)],e)[0]; hc=np.histogram(CO.S[(~CO.s)&(CO.op==op)],e)[0]*sc; print('  S edges',e,'\n  data',h,'\n  cos',hc.round(1))
for t in('b12m','spl','sls','swl'):
    d,n=simE(t); f_=R.f.unstack().to_numpy(); q_=R.c.unstack().to_numpy(); a=d.arm.to_numpy(); ed=.9*PT[:,None]/K; ed=(ed/(f_-q_*ed))[a]; h=d[d.hw]; y=d[(d.Wm>=.9*(WT/W)[a])&(d.P>=ed.min(1))]; m=h.merge(y[['e','arm','P','hw']],on='e',suffixes=('','2')); m=m[(m.arm!=m.arm2)&((m.arm<m.arm2)|~m.hw2)]; op=(m.arm-m.arm2).abs()==2; print(t,'own',len(h),'opp %.3f+-%.3f adj %.3f+-%.3f %%'%(100*op.sum()/len(h),100*max(op.sum(),1)**.5/len(h),100*(~op).sum()/len(h),100*max((~op).sum(),1)**.5/len(h)),np.histogram((m.P+m.P2)[op],e)[0])

print('independent halves (alternate sub-runs), share of plastic-born 12B from the opposite arms, 0.90 % per plastic-born trigger:')
for h in(0,1): n=((~O.s)&O.op&(O.half==h)).sum(); k=((~CO.s)&CO.op).sum()*sc/2; print(h,n,'%.3f+-%.3f %%'%(100*(n-k)/(NH[h]*.951),100*n**.5/(NH[h]*.951)))
