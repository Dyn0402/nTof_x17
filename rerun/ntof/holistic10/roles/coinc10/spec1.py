"""spec1.py -- single spectra per hard pulse of every element and place (library) against the missing singles of role soft (obs.npz bands) -> spec1.csv"""
from cmpa import *; o=np.load('/media/ucla/work/ntof_pass2/holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; B6=['W0.5-0.8','W0.8-1.2','W1.2-2','P2.5-3','P3-5','P5-7']; ix=[L.index(b) for b in B6]; kk=[iW(.5,.8),iW(.8,1.2),iW(1.2,2.),iP(2.5,3.),iP(3.,5.),iP(5.,7.)]
m=Model('3he'); cl=m.pt.cl.to_numpy(); Pt=m.P.mean(0).sum(2); O=[]; Y={}
for p in('none','B4C','3He'):
    d=o['d_'+p].sum(0)[ix]; g=(o['g_'+p]).sum(1)[:,ix]; e=o['g_E_3He' if p=='3He' else 'g_E_none'].sum((0,1))[ix]; hd=d[4:].sum(); al=dict(none=.85,B4C=.8,**{'3He':.63})[p]; ot=g[2:].sum(0); oth=(1-NF[p][0])*hd-al*g[1][4:].sum()-e[4:].sum(); k=max(oth,0)/ot[4:].sum(); y=d-g[0]-al*g[1]-e-k*ot; er=np.sqrt((.05*d)**2+(.1*g[0])**2+(.25*(al*g[1]+e+k*ot))**2); Y[p]=(y/y[4:].sum(),er/y[4:].sum()); print(p,'missing per missing hard pulse',dict(zip(B6,Y[p][0].round(2))),'+-',Y[p][1].round(2),'scale of the other captures %.2f'%k)
if __name__=="__main__":
  for c_ in("near","mid","shell","h1","h2"):
      sel=np.flatnonzero(cl==c_)
      for z in(6,7,11,13,14,16,17,19,20,22,24,25,26,28,29):
          c1=spec(z)[0]; x=np.einsum('p,pjk,j->k',m.w[sel],Pt[sel],c1); v=np.array([x[k].sum() for k in kk]); v/=v[4:].sum(); r=dict(src=lev.SY[z],place=c_,**dict(zip(B6,v)))
          for p in Y: a,s=Y[p]; q=np.r_[0:4,5]; r['chi2 '+p]=(((a-v)[q])**2/(s[q]**2+(.1*v[q])**2)).sum()
          O.append(r)
  O=pd.DataFrame(O); O.to_csv('spec1.csv',index=False); print(O[O.place.isin(['near','mid','shell'])].round(2).to_string())
