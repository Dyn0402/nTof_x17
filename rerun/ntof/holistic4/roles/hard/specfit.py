"""specfit.py -- spectrum (3-9 MeV, bars A1 A2 B2, width 10 % at 4 MeV) of data against Geant4 (+ beam edge) + k x chlorine as simulated in the PVC, + scaled mixture, + nothing; free energy scale +-4 %, H factor. Uses the PVC run given. -> specfit.csv, fig_spectrum.png"""
from lib import *; P['a']=.20; P['b']=.02; import csv,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
E=np.arange(2.75,9.01,.25); c=(E[1:]+E[:-1])/2; T=[1.0079,11.]; bb=['A1','A2','B2']; ii=[BARS.index(b) for b in bb]
def tm(x):
    b=bars(x); k=np.isin(b[:,4],ii)&(b[:,1]>T[0])&(b[:,1]<T[1]); b=b[k]; return np.histogram(b[:,0],E,weights=b[:,2])[0],np.histogram(b[:,0],E,weights=b[:,2]**2*4)[0]
O=defaultdict(list); NT=0
for j,s in enumerate(sys.argv[1:]):
    t,n=s.split(':'); NT+=int(n); a=uproot.open(f'sim/{t}_clu.root')['clu'].arrays(['p','arm','t','kind','Z'],library='np')
    for k in a: O[k].append(a[k])
x={k:np.concatenate(v) for k,v in O.items()}; k=(x['Z']==17)&(x['kind']==1); x={a:b[k] for a,b in x.items()}; x['ms']=x['t']/1e6; x['w']=np.full(k.sum(),ana.npulse(.001,2)/NT)
P0=dict(P['a']); keep=ii; 
b=bars(x,8); k=(b[:,1]>T[0])&(b[:,1]<T[1]); cl=np.histogram(b[k,0],E,weights=b[k,2])[0]; cl=np.convolve(np.r_[cl[0],cl,cl[-1]],[.25,.5,.25],'valid'); print('Cl counts of 8 bars',cl.sum())
R=[]; fg,ax=plt.subplots(1,3,figsize=(10.5,3.8))
for a_,p in zip(ax,('none','B4C','3He')):
    g,vg=tm(loadmc(p)); e,ve=tm(loadmc('E_3He' if p=='3He' else 'E_none')); best={}
    for nm,X in(('nothing',None),('Geant4 mixture',g),('chlorine',cl)):
        for sc in(.96,.98,1.,1.02,1.04):
            d,v=cube(p,T,E,sc=sc,bars_=bb); d=d.sum((0,1)); v=v.sum((0,1)); f=0.
            for _ in range(5):
                s2=v+vg*(1+(f if nm=='Geant4 mixture' else 0))**2+ve+(.04*d)**2; f=0 if X is None else ((d-g-e)*X/s2).sum()/(X*X/s2).sum()
            m=g+e+(0 if X is None else f*X); chi=((d-m)**2/s2).sum()+((sc-1)/.02)**2
            if nm not in best or chi<best[nm][0]: best[nm]=(chi,sc,f,(0 if X is None else f*X[(c>3)&(c<7)].sum()),m,d,s2)
    for nm,b in best.items(): R.append(dict(per=p,added=nm,chi2=b[0],ndf=len(c)-1,scale=b[1],factor=b[2],hard_added=b[3]))
    d,v=cube(p,T,E,sc=1.,bars_=bb); d=d.sum((0,1)); a_.errorbar(c,d,np.sqrt(v.sum((0,1))+(.04*d)**2),fmt='o',ms=3.5,color='k',label='data'); a_.stairs(g+e,E,color='#2a78d6',label='Geant4'); a_.fill_between(E,np.r_[g+e-np.sqrt(vg+ve),0],np.r_[g+e+np.sqrt(vg+ve),0],step='post',color='#2a78d6',alpha=.2,lw=0); f=best['chlorine'][2]; a_.stairs(g+e+f*cl,E,color='#1baf7a',label='Geant4 + chlorine, fitted'); a_.set(yscale='log',title={'none':'no target','B4C':'B₄C','3He':'³He capsule'}[p],xlabel='plastic energy [MeV]')
ax[0].set_ylabel('pulses per 7×10¹² p and 0.25 MeV'); ax[0].legend(frameon=False,fontsize=9); fg.tight_layout(); fg.savefig('fig_spectrum.png',dpi=150); R=pd.DataFrame(R); R.to_csv('specfit.csv',index=False); print(R.round(2).to_string()); print(R.groupby('added').chi2.sum())
