"""c2c.py -- error budget of the 7-9 MeV ratio: gain, bend, width, skewness, pile-up, 12B and cosmic subtraction, weights, Geant4 statistics; per bar and per target; gain that would remove the excess."""
from c2b import *; f=lambda lo,hi:slice(np.searchsorted(E,lo),np.searchsorted(E,hi)); WN={'3-7':f(3,7),'7-9':f(7,9),'9-11':f(9,11)}; PS=('none','B4C','3He'); ED=dict(none='E_none',B4C='E_none',**{'3He':'E_3He'})
def pileup(per,tau=40e-9,g=1.):
    """expected net change of the counts per pulse in each E bin from two pulses of one bar within tau (sum of the two light values), using the measured spectrum above 5 mV in 300 log time bins"""
    e=np.arange(0,14.01,.05); mid=(e[1:]+e[:-1])/2; out=np.zeros(len(E)-1)
    for b in BARS:
        for r in RUN[per]:
            z=Z(r); q=float(z['Q_'+b[0]])/sum(float(Z(x)['Q_'+b[0]]) for x in RUN[per]); lt=z['TE']; i0,i1=np.searchsorted(lt,[T0,T1])
            for i in range(i0,i1,5):
                h=z['H_'+b][i:i+5].sum(0)/float(z['Q_'+b[0]]); n=np.diff(np.interp(law(e,b,per,g),z['AE'],np.r_[0,np.cumsum(h)])); dt=(lt[min(i+5,300)]-lt[i])*1e-3
                c=np.convolve(n,n)[:2*len(n)]; em=np.arange(len(c))*.05+.05; a=np.histogram(em,E,weights=c)[0]*tau/dt; l=np.histogram(mid,E,weights=n)[0]*2*n.sum()*tau/dt; out+=q*(a-l)
    return out
if __name__=='__main__':
    KEY=('none','B4C','3He','E_none','E_3He','E_nopb'); base={s:sim(s) for s in KEY}
    def rat(per,D,G=base,nm='7-9',edge=None): s=WN[nm]; return D[0][:,s].sum()/(G[per][0]+G[edge or ED[per]][0])[:,s].sum()
    D0={p:data(p) for p in PS}
    print('variant: 3-7 | 7-9 lead | 7-9 no lead, none B4C 3He')
    def show(t,D,G=base): print(t.ljust(26),np.array([rat(p,D[p],G,'3-7') for p in PS]),np.array([rat(p,D[p],G) for p in PS]),np.array([rat(p,D[p],G,edge='E_nopb') for p in PS]),flush=True)
    show('base',D0)
    for g in(.96,.98,1.02,1.04): show(f'early gain x{g}',{p:data(p,gb=[g]*8) for p in PS})
    for s in(.95,1.05): show(f's x{s}',{p:data(p,ds=s) for p in PS})
    show('12B x.7',{p:data(p,f=.7) for p in PS}); show('12B x1.3',{p:data(p,f=1.3) for p in PS})
    for kw in(dict(wx=.85),dict(wx=1.15),dict(sk=0.),dict(sk=2.2),dict(db=.06),dict(lu=False)): show(str(kw),D0,{s:sim(s,**kw) for s in KEY})
    pu={p:pileup(p) for p in PS}
    for p in PS: print('pile-up 40 ns',p,'per bin',pu[p],' 7-9: %.2f of %.1f'%(pu[p][WN['7-9']].sum(),D0[p][0][:,WN['7-9']].sum()))
    print('statistics 7-9'); 
    for p in PS:
        for ed in(ED[p],'E_nopb'): s=WN['7-9']; d=D0[p][0][:,s].sum(); a=(base[p][0]+base[ed][0])[:,s].sum(); va=(base[p][1]+base[ed][1])[:,s].sum(); print(p,ed,'data %.1f+-%.2f  G4 target %.2f+-%.2f edge %.2f+-%.2f  ratio %.2f+-%.2f'%(d,np.sqrt(D0[p][1][:,s].sum()),base[p][0][:,s].sum(),np.sqrt(base[p][1][:,s].sum()),base[ed][0][:,s].sum(),np.sqrt(base[ed][1][:,s].sum()),d/a,d/a*np.sqrt(va)/a))
    print('per bar 7-9 net counts (G4: mean of 8 bars)'); 
    for p in PS: x=D0[p][0]; print(p,'data 7-9 per bar',x[:,WN['7-9']].sum(1),' 5-7',x[:,f(5,7)].sum(1),' tail',x[:,WN['7-9']].sum(1)/x[:,f(5,7)].sum(1),' G4 tail all bars %.3f'%((base[p][0]+base[ED[p]][0])[:,WN['7-9']].sum()/(base[p][0]+base[ED[p]][0])[:,f(5,7)].sum()))
