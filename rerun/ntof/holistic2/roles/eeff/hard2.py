"""hard2.py -- method 2 with the capture leak measured.  Bands of plastic energy; in band e: tracks(t)/live = eff(t) [K_e(t) + x_e N_e(t)], K = 12B + cosmics tracks extrapolated from > 25 ms, N = triggers above the 12B + cosmics extrapolation, x_e = track share of these extra triggers in a fully working chamber.
x_e comes from 14-20 ms (both classes), where eff = 1 is taken from the crossing electrons (0.98-1.01 +- 0.02).  Live fraction: live_corrected.csv.  eff(t) is the weighted mean over bands."""
from lib import *; import hard
LC=pd.read_csv('live_corrected.csv'); T=[]
def lv(R): 
    f=[LC[(LC.cls==('ded' if c else 'par'))&(LC.lo<=(a+b)/2)&(LC.hi>(a+b)/2)].ratio.iloc[0] if (a+b)/2<11 else 1. for c,a,b in zip(R.ded,R.lo,R.hi)]; return np.array(f)
def tab(parity=None):
    B=[(6.3,7.),(7.,8.),(8.,12.)] ; D=[]
    for i,b in enumerate(B):
        R=hard.run(*b,parity); f=lv(R); R['Kx']=R.k/R.eff_k.replace(0,np.nan); D.append(R.assign(band=i,f=f))
    D=pd.concat(D); D['nexp']=D.n/D.n_exp
    # expected tracks: recompute from err-free ratio, k = eff_k * ek ; for k = 0 use neighbouring ratio nexp
    F=D[D.lo>=28].groupby(['arm','ded','band']).apply(lambda z:pd.Series(dict(r=(z.Kx).sum()/z.nexp.sum())),include_groups=False).reset_index(); D=D.merge(F,on=['arm','ded','band']); D['ek']=D.Kx.fillna(D.nexp*D.r)*D.f; D['en']=D.nexp*D.f; D['N']=D.n-D.en; X={}
    for (a,i),g in D[(D.lo>=14)&(D.lo<20)].groupby(['arm','band']): x=(g.k-g.ek).sum()/g.N.sum(); X[a,i]=(x,np.sqrt(g.k.sum()+(.012*g.ek.sum())**2)/g.N.sum())
    O=[]
    for (a,c,lo,hi),g in D[D.lo<25].groupby(['arm','ded','lo','hi']):
        x=np.array([X[a,i][0] for i in g.band]); sx=np.array([X[a,i][1] for i in g.band]); m=g.ek.to_numpy()+x*g.N.to_numpy(); e=g.k.to_numpy()/m; w=m; E_=(g.k.sum())/m.sum(); s=np.sqrt(max(g.k.sum(),1))/m.sum(); ss=E_*np.sqrt(((sx*g.N.to_numpy())**2).sum())/m.sum(); O.append(dict(arm=a,ded=c,lo=lo,hi=hi,k=g.k.sum(),eff=E_,stat=s,sx=ss,err=np.hypot(s,ss),band0=e[0],band1=e[1],band2=e[2]))
    return pd.DataFrame(O),X
if __name__=='__main__':
    O,X=tab(); print({k:(round(v[0],3),round(v[1],3)) for k,v in X.items()}); O.to_csv('hard2.csv',index=False); print(O.round(3).to_string())
