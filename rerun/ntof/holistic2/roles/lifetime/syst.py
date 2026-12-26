"""syst.py -- variations of the fit of sample L (and H) -> syst.csv (blinded: differences are scaled by the same factor, < 7 %)"""
import fit,main12b as m; from main12b import *
rows=[]; bL=L_(T0L); bH=H_(T0H); nb=(d.R.nb0+d.R.nb1).sum()
def add(s,lab,o,ref=None): ref=ref or (bL if s=='L' else bH); rows.append(dict(sample=s,variation=lab,tau=bl(o['tau']),err=o['err'],shift=bl(o['tau'])-bl(ref['tau']),chi2=o['chi2'],ndf=o['ndf'],dchi2=o['chi2']-ref['chi2'],n=o['p'][4]*5 if len(o['p'])>4 else 0,amp=o['p'][3]))
add('L','nominal',bL); add('H','nominal',bH)
def scaled(E,f=1.,**k):
    g=get(E,**k); g['cos']=g['cos']*f; return g
for f in(.97,1.03): add('L',f'cosmic rate x{f}',fitL(scaled(L,f,t0=T0L),slow=slow(L)[0],eslow=slow(L)[1])); add('H',f'cosmic rate x{f}',fitH(scaled(H,f,t0=T0H),shape=capshape(T0H),slow=slow(H)[0]))
for sg in(-1,1): add('L',f'slow activity {sg:+d} sigma',L_(T0L,slow=(slow(L)[0]+sg*slow(L)[1],0.))); add('H',f'slow activity {sg:+d} sigma',H_(T0H,slow=(slow(H)[0]+sg*slow(H)[1],0.)))
add('L','no slow activity',L_(T0L,slow=(0,0))); add('L','constant free',L_(T0L,free_const=True))
for n in(3.5,4.,4.5,5.): add('L',f'tail power {n} fixed',L_(T0L,n=n))
fit.MAXW=True
add('L','tail x Maxwell(300 K), n free',L_(T0L)); add('L','tail x Maxwell(300 K), n = 4',L_(T0L,n=4.)); add('L','tail x Maxwell(300 K), n = 4, 25 ms',L_(25.,n=4.)); fit.MAXW=False
add('L','13B at 1.1 % of 12B',L_(T0L,x13=.011)); add('H','13B at 1.1 % of 12B',H_(T0H,x13=.011))
add('H','no capture leak',H_(T0H,leak=False))
g=get(L,t0=T0L); g0=dict(g); g0['acc']=g['acc']*0; add('L','accidentals not subtracted',fitL(g0,slow=slow(L)[0])); g0['acc']=g['acc']*2; add('L','accidentals x2',fitL(g0,slow=slow(L)[0]))
for t1 in(60.,70.): add('L',f'end of the fit {t1} ms',L_(T0L,t1=t1)); add('H',f'end of the fit {t1} ms',H_(T0H,t1=t1))
# gain drift: spectrum of 12B itself in slices of time
e=d.EE; N=d.H[...,0,:].sum((0,1,4)); ac=d.H[...,1,:].sum((0,1,4)); T=d.TE; c=d.O.sum((0,1))/d.Toff*nb; n0=len(e)-1
def sp(a,b): k=(T[:-1]>=a)&(T[1:]<=b); y=N[:,k].sum(1); cc=c*(b-a)*1e-3; return y-cc-ac[:,k].sum(1),y+cc**2/np.maximum(d.O.sum((0,1)),1)
late,_=sp(40.,79.); cum=np.r_[0,np.cumsum(late)]
def shift(g): return np.diff(np.interp(np.clip(e/(1+g),e[0],e[-1]),e,cum))      # spectrum if the gain is 1+g (first bin unusable: nothing below 3.3 MeV)
dg=(shift(.01)-shift(-.01))/.02; res=[]
for a,b in((25,28),(28,32),(32,36),(36,40),(40,45),(45,50),(50,60),(60,79)):
    y,v=sp(a,b); cap=np.zeros(n0); k=np.arange(8,13) if a<36 else np.arange(1,13)          # E >= 8.5 MeV only where captures are left
    k=np.arange(8,13); A=np.stack([late[k],dg[k]],1); W=1/v[k]; C=np.linalg.inv((A*W[:,None]).T@A); x=C@((A*W[:,None]).T@y[k]); res.append(((a+b)/2,x[1]/x[0],C[1,1]**.5/x[0]))
res=np.array(res); print('gain relative to the mean of 40-79 ms:',res.round(4).tolist()); np.save('gain.npy',res)
w=1/res[:,2]**2; Aa=np.stack([np.ones(len(res)),np.exp(-(res[:,0]-25)/10)],1); C=np.linalg.inv((Aa*w[:,None]).T@Aa); x=C@((Aa*w[:,None]).T@res[:,1]); print('gain drift amplitude at 25 ms (10 ms recovery): %.4f +- %.4f'%(x[1],C[1,1]**.5))
i3=[i for i in range(n0) if e[i]>=L[0]-1e-6 and e[i+1]<=L[1]+1e-6]; f=late/np.diff(e); sL=(e[i3[0]]*f[i3[0]]-e[i3[-1]+1]*f[i3[-1]+1])/late[i3].sum(); iH=[8,9,10,11,12][:5]; sH=(e[8]*np.sqrt(f[7]*f[8])-13*np.sqrt(f[12]*f[13]))/late[8:13].sum(); print('d ln N / d ln gain: L %.2f  H %.2f'%(sL,sH))
for s,E,t0,k in(('L',L,T0L,sL),('H',H,T0H,sH)):
    for am in(.005,): 
        g=get(E,t0=t0); tm=(g['T'][1:]+g['T'][:-1])/2; g=dict(g); g['n']=g['n']*(1+k*am*np.exp(-(tm-25)/10)); add(s,f'gain +{am*100} % at 25 ms, 10 ms recovery',fitL(g,slow=slow(L)[0]) if s=='L' else fitH(g,shape=capshape(T0H),slow=slow(H)[0]))
R=pd.DataFrame(rows); R.to_csv('syst.csv',index=False); print(R.round(3).to_string())
