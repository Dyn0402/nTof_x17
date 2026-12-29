"""g2.py -- gain per time slice, all bars, with variations and splits -> gain_shape.csv, w/gain2.npz (replaces g1.py)"""
from shape2 import *; from concurrent.futures import ProcessPoolExecutor as PE; rows=[]; OUT={}
def job(a): lab,i,ed,sl,sel,nb,k=a; q=None if sel is None else A[eval(sel,{'A':A})]; f=Fit2(hist(ed,sl,i,q),cosm(ed,i),nb,ed,sl,i,**k).run(); return f.g,f.Vg,f.chi,f.ndf,f.K,f.eK
def run(P,lab,ed=ED,sl=SL,sel=None,nb=NB,**k):
    o=list(P.map(job,[(lab,i,ed,sl,sel,nb,k) for i in range(8)])); m,V,c,nd=comb([(x[0],x[1]) for x in o]); OUT[lab]=(m,V); fr=[s for s in sl[:-1] if s<k.get('ref',42.)-1e-6]
    if lab in('all','offset, mV'):
        for i,x in enumerate(o): rows.append(dict(sample=lab+' '+'ABCD'[i//2]+str(i%2+1),**{f'g{s:.0f}':v for s,v in zip(fr,x[0])},**{f'e{s:.0f}':v for s,v in zip(fr,np.sqrt(np.diag(x[1])))},chi2=x[2],ndf=x[3])); print('  ','ABCD'[i//2]+str(i%2+1),np.round(x[0],2),np.round(np.sqrt(np.diag(x[1])),2),f'chi2 {x[2]:.0f}/{x[3]} cosmics {x[4]:.3f}+-{x[5]:.3f}')
        OUT[lab+' bars']=(np.array([x[0] for x in o]),np.array([x[1] for x in o]))
    rows.append(dict(sample=lab,**{f'g{s:.0f}':v for s,v in zip(fr,m)},**{f'e{s:.0f}':v for s,v in zip(fr,np.sqrt(np.diag(V)))},chi2=sum(x[2] for x in o),ndf=sum(x[3] for x in o),chi_bars=c,ndf_bars=nd)); print(f'{lab:26s}',np.round(m,3),'+-',np.round(np.sqrt(np.diag(V)),3),f'chi2 {sum(x[2] for x in o):.0f}/{sum(x[3] for x in o)} bars {c:.0f}/{nd}',flush=True)
if __name__=='__main__':
    N0,N1=RN.n0.sum(),RN.n1.sum(); ev=RN.run%2==0; n=RN.n0+RN.n1
    with PE(2) as P:
        run(P,'all'); run(P,'offset, mV',mode='off'); run(P,'captures harden',hard=1.); run(P,'cosmics fixed',ek=1e-4); run(P,'cosmics prior 20 %',ek=.2)
        run(P,'capture prior 0.15',cprior=.15); run(P,'capture prior 2',cprior=2.); run(P,'captures end 7.7',ecap=7.7); run(P,'captures end 8.5',ecap=8.5)
        run(P,'from 4.1 MeV',ed=ED[ED>=4.09]); run(P,'from 5.1 MeV',ed=ED[ED>=5.09])
        run(P,'dedicated',sel="A['c']==1",nb=N1); run(P,'parasitic',sel="A['c']==0",nb=N0); run(P,'even',sel="A['odd']==0",nb=n[ev].sum()); run(P,'odd',sel="A['odd']==1",nb=n[~ev].sum())
        run(P,'from 18 ms',sl=SL[SL>=16]); run(P,'reference 55-79 ms',ref=55.)
    pd.DataFrame(rows).to_csv('gain_shape.csv',index=False); np.savez('w/gain2.npz',**{k.replace(' ','_').replace(',','')+x:v[j] for k,v in OUT.items() for j,x in enumerate(('_m','_V'))})
