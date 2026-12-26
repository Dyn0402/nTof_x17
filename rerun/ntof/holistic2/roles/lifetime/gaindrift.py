"""gaindrift.py -- plastic gain against time since the flash, from three rulers: (1) 12B spectrum 8.5-13 MeV, (2) 9-13 MeV (no capture leak expected), (3) 12B spectrum 9-13 with a free leak in the first bin, (4) cosmics above 13 MeV. Amplitude of a 10 ms and a 30 ms recovery -> gaindrift.csv"""
import main12b as m; from main12b import *
e=d.EE; nb=(d.R.nb0+d.R.nb1).sum(); H_all=d.H; T=d.TE; Ob=d.O.sum(0)/d.Toff*nb; rows=[]
SL=[(20,25),(25,28),(28,32),(32,36),(36,40),(40,45),(45,50),(50,60),(60,79)]
def run(ks,lab,bars=range(8)):
    b=list(bars); N=H_all[:,b][...,0,:].sum((0,1,4)); ac=H_all[:,b][...,1,:].sum((0,1,4)); c=Ob[b].sum(0); o=d.O[:,b].sum((0,1))
    def sp(a,z): k=(T[:-1]>=a)&(T[1:]<=z); y=N[:,k].sum(1); cc=c*(z-a)*1e-3; return y-cc-ac[:,k].sum(1),y+cc**2/np.maximum(o,1)
    late,_=sp(40.,79.); cum=np.r_[0,np.cumsum(late)]; sh=lambda g:np.diff(np.interp(np.clip(e/(1+g),e[0],e[-1]),e,cum)); dg=(sh(.01)-sh(-.01))/.02; res=[]
    for a,z in SL:
        if a<25 and ks[0]<9: continue
        y,v=sp(a,z); k=np.array(ks); A=np.stack([late[k],dg[k]],1); W=1/v[k]; C=np.linalg.inv((A*W[:,None]).T@A); x=C@((A*W[:,None]).T@y[k]); res.append(((a+z)/2,x[1]/x[0],C[1,1]**.5/x[0]))
    r=np.array(res); out=dict(ruler=lab)
    for tr in(10.,30.):
        A=np.stack([np.ones(len(r)),np.exp(-(r[:,0]-25)/tr)],1); w=1/r[:,2]**2; C=np.linalg.inv((A*w[:,None]).T@A); x=C@((A*w[:,None]).T@r[:,1]); out[f'a{tr:.0f}']=x[1]; out[f'e{tr:.0f}']=C[1,1]**.5; out[f'chi{tr:.0f}']=((r[:,1]-A@x)**2*w).sum()
    out['ndf']=len(r)-2; rows.append(out); return r
print(run(range(8,13),'12B 8.5-13').round(4).tolist()); print(run(range(9,13),'12B 9-13').round(4).tolist()); run(range(10,13),'12B 10-13'); 
# cosmics > 13 MeV: rate vs time, index d ln R/d ln g per bar averaged
hi=e[:-1]>=13; g1=d.O.sum((0,1))[hi].sum(); N=H_all[:,:,hi][...,0,:].sum((0,1,2,4)); r=[]; idx=2.6
for a,z in SL: k=(T[:-1]>=a)&(T[1:]<=z); n=N[k].sum(); c=Ob[:,hi].sum()*(z-a)*1e-3; r.append(((a+z)/2,(n/c-1)/idx,n**.5/c/idx))
r=np.array(r); o=dict(ruler='cosmics > 13 MeV')
for tr in(10.,30.): A=np.stack([np.ones(len(r)),np.exp(-(r[:,0]-25)/tr)],1); w=1/r[:,2]**2; C=np.linalg.inv((A*w[:,None]).T@A); x=C@((A*w[:,None]).T@r[:,1]); o[f'a{tr:.0f}']=x[1]; o[f'e{tr:.0f}']=C[1,1]**.5; o[f'chi{tr:.0f}']=((r[:,1]-A@x)**2*w).sum()
o['ndf']=len(r)-2; rows.append(o); R=pd.DataFrame(rows); R.to_csv('gaindrift.csv',index=False); print(R.round(4).to_string())
# effect on tau of L and H
for s,E,t0,k in(('L',L,T0L,1.32),('H',H,T0H,9.1)):
    g=get(E,t0=t0); tm=(g['T'][1:]+g['T'][:-1])/2; f=(lambda g:fitL(g,slow=slow(L)[0])) if s=='L' else (lambda g:fitH(g,shape=capshape(T0H),slow=slow(H)[0])); r0=f(g)['tau']
    for tr in(10.,30.): h=dict(g); h['n']=g['n']/(1+k*(-.01)*np.exp(-(tm-25)/tr)); print(s,f'data corrected for a gain 1 %% low at 25 ms, recovery {tr:.0f} ms: shift of tau (blind units) %.3f'%(bl(f(h)['tau'])-bl(r0)))
