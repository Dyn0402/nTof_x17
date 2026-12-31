"""page.py -- the new Geant4 runs in the method of the results page (refsoft's toy e3.py), 28Al factors, limit, capsule budget -> page.csv, page.txt, budget.csv
The flux factor .96 is inside ana.npulse (checked against stored weights); refsoft and al28 multiplied by it a second time. fl=.96 reproduces the page, fl=1 is right."""
import numpy as np,pandas as pd
t=pd.read_csv('table10.csv'); o=np.load('../../holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; j=[L.index('P3-5'),L.index('P5-7')]; j5=[L.index('P3-5')]; g=lambda s,v,q:t[(t.set==s)&(t.version==v)&(t.quantity==q)][['value','err']].iloc[0].to_numpy()
P=('none','B4C','3He'); ED=lambda p:'E_3He' if p=='3He' else 'E_none'; N=40000; RAW=dict(none=(283,277),B4C=(417,404),**{'3He':(1259,1224)}); PG=dict(none=1.58,B4C=2.08,**{'3He':2.4}); O=[]
def parts(p,v):       # H, Al, others: (target, edge), and the statistical variance
    if v=='page': a,b=[o['g_'+x][:,:,j].sum((1,2)) for x in(p,ED(p))]; return np.array([[a[0],a[1],a[2:].sum()],[b[0],b[1],b[2:].sum()]]),sum(o['gv_'+x][:,:,j].sum() for x in(p,ED(p)))
    r=[]; 
    for s in(p,ED(p)): h,a,n=[g(s,v,q)[0] for q in('hard 3-7','hard Al','hard 3-7 not H')]; r.append([h-n,a,n-a])
    return np.array(r),g(p,v,'hard 3-7')[1]**2+g(ED(p),v,'hard 3-7')[1]**2
def miss(p,v,fl,al,noAl=False):
    rng=np.random.default_rng(2); G,var=parts(p,v); d=o['d_'+p][:,j].sum(); n=rng.normal; s=n(0,.025,N)+n(0,.02,N); ei=n(1,.15,N); D=d*(1+1.1*s); a=np.ones(N) if noAl else n(*al,N).clip(0)*n(1,.15,N)   # slope of the counts with the energy scale, from the band slopes of e3.py (first guess 2.6 was too large: errors 30 % above those of refsoft)
    A=fl*a*(G[0,1]+ei*G[1,1]); K=fl*np.exp(n(0,.25,N))*(G[0,2]+ei*G[1,2]); H=fl*n(1,.08,N)*(G[0,0]+ei*G[1,0]); M=D-n(1,.02,N)*(A+K+H)+n(0,var**.5,N); c=[fl*(1 if noAl else al[0])*G[:,1].sum(),fl*G[:,2].sum(),fl*G[:,0].sum()]
    return d,c,d-sum(c),M.std()
oa=dict(none=(.92,.15),B4C=(.75,.2),**{'3He':(.64,.09)}); tot=lambda p,v,q:g(p,'old scaled' if v=='old scaled' else v,q)[0]+g(ED(p),'old raw' if v=='old scaled' else v,q)[0]
na={p:tuple(np.array(oa[p])*.96*tot(p,'old scaled','Al28 plastics')/tot(p,'new raw','Al28 plastics')) for p in P}; ca={p:tuple(np.array(oa[p])*.96) for p in P}; print('28Al factors: page',oa,'\n page without the second .96',{k:np.round(v,3).tolist() for k,v in ca.items()},'\n new',{k:np.round(v,3).tolist() for k,v in na.items()})
for p in P:
    G=parts(p,'new raw')[0].sum(); e=(g(p,'new raw','hard 3-7')[1]**2+g(ED(p),'new raw','hard 3-7')[1]**2)**.5; d=o['d_'+p][:,j].sum(); nl=G-g(ED(p),'new raw','hard 3-7')[0]+(g('E_nopb','new raw','hard 3-7')[0])
    print(f'\n{p}: Geant4 new {G:.1f}+-{e:.1f}; ratio, page {PG[p]}; new with the numerator of the page {RAW[p][1]}: {RAW[p][1]/G:.2f}+-{RAW[p][1]/G*np.hypot(e/G,RAW[p][1]**-.5*.3):.2f}; refsoft raw {RAW[p][0]/G:.2f}; 12B taken out {d/G:.2f}; edge without lead {d/nl:.2f}')
    for lab,v,fl,al,no in(('page as printed','page',.96,oa[p],0),('page, .96 once','page',1.,ca[p],0),('new, page method','new raw',1.,na[p],0),('new, 28Al factor 1','new raw',1.,na[p],1)):
        d,c,m,s=miss(p,v,fl,al,no); print(f'   {lab:20s} data {d:.0f} Al {c[0]:.0f} other {c[1]:.0f} H {c[2]:.1f} missing {m:.0f}+-{s:.0f} = {100*m/d:.0f}+-{100*s/d:.0f} %'); O.append(dict(target=p,case=lab,data=d,al=c[0],other=c[1],H=c[2],missing=m,err=s,share=m/d,eshare=s/d,g4=G,g4err=e,ratio=d/G,ratio_page_numerator=RAW[p][1]/G,ratio_nolead=d/nl))
pd.DataFrame(O).to_csv('page.csv',index=False)
print('\n28Al with 3He, data / Geant4 (bars 353.5 = .70 x 505, 357 with edge; walls 600)')
for q,d,old in(('Al28 plastics',353.5,505),('Al28 walls',600,598)):
    n,en=g('3He','new raw',q); E=g('E_3He','new raw',q)[0]; s=g('3He','old scaled',q)[0]; print(f'{q}: page {d/old:.2f}; .96 once {d/(old/.96):.2f}; my old scaled {s:.0f} against {old/.96:.0f}; new, no edge {d/n:.3f}; with edge {d/(n+E):.3f}')
r=lambda e:(600/(g('3He','new raw','Al28 walls')[0]+e*g('E_3He','new raw','Al28 walls')[0]))/(353.5/(g('3He','new raw','Al28 plastics')[0]+e*g('E_3He','new raw','Al28 plastics')[0])); print('walls / bars, no edge %.2f, with edge %.2f'%(r(0),r(1)))
f=.96*tot('3He','old scaled','Al28 plastics')/tot('3He','new raw','Al28 plastics'); print(f'limit on early aluminium pulses 1.3 -> {1.3*f:.2f} (range of the factor by walls {1.3*.96*tot("3He","old scaled","Al28 walls")/tot("3He","new raw","Al28 walls"):.2f})')
for p in P: G,_=parts(p,'new raw'); d=o['d_'+p][:,j].sum(); print(p,'with the limit',[f'{k:.2f}: {100*(d-G.sum()+(1-k)*G[:,1].sum())/d:.0f} % unexplained' for k in(1.3*f,)])
