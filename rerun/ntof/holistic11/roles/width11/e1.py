"""e1.py -- energy scale of the plastics: V by energy with the data scale x .95, 1, 1.05; and V by charge per length (muons against electrons)"""
from beamw import *
O=[]; P=det()['mu']
for a in 'ACD':
    d0=data(a); d0=d0[clean(d0.x,d0.y,a)]; d0['s']=(d0.x-LC[a]*d0.tx)/np.sqrt(1+d0.tx**2); q=load(a); s=(q.s0+q.e).to_numpy(float); w0=weight(q,VAR['page']); 
    for sc_ in(.95,1.,1.05):
        for lo,hi in((3,3.5),(3.5,4),(4,5),(5,6),(6,9),(3,9)):
            E=d0.E*sc_; k=E.between(lo,hi); j=q.E.between(lo,hi).to_numpy(); w=ew(E[k],q.E[j],w0[j]); f=fitb(d0.s[k].to_numpy(),s[j],w,q.id[j].to_numpy()); O.append((a,sc_,lo,hi,f['V']))
    d=d0[d0.E.between(3,9)].copy(); d['g']=d.groupby((d.E*2).astype(int)).q.transform(lambda x:pd.qcut(x.rank(method='first'),4,labels=False)); m=med(d.s); ds=d[(d.s-m).abs()<60]; line=f'{a} width2 by charge quartile '+' '.join(f'{r68(ds.s[ds.g==i])**2:.0f}' for i in range(4))+' | median q '+' '.join(f'{ds.q[ds.g==i].median():.0f}' for i in range(4))
    if a!='D':
        c='C' if a=='A' else 'A'; w=P[(P['rx'+c].abs()<50)&(P['ry'+c].abs()<50)&(P['ry'+a].abs()<60)&(P['rx'+a].abs()<80)]; ed=[ds.q.quantile(x) for x in(.25,.5,.75)]; i=np.digitize(w['q_per_len'+a].fillna(0),ed); line+=' | muons in the same charge classes [mrad] '+' '.join(f"{r68(w['rx'+a][i==k]):.1f} ({(i==k).sum()})" for k in range(4))
    print(line)
O=pd.DataFrame(O,columns='arm scale lo hi V'.split()); O.to_csv('e1.csv',index=False); print(O.pivot_table(index=['arm','scale'],columns='lo',values='V').round(1).to_string()); print('3-9 in total:',O[(O.lo==3)&(O.hi==9)].round(1).values.tolist())
