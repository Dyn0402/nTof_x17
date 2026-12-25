"""r2/q3d.py -- captures: data (own arm, randoms removed) against the refolded library, and against a mixture in which the missing part of the tracked capture yield is given the pair fraction of gammas from outside (calo/sim gtb, gsd)"""
from cap import *; import glob
PR=pd.read_csv('r2/q3_prediction.csv'); PR['source']=PR.source.str.strip(); Y={'A':(2.008,.355,.454,.184),'C':(2.841,.540,.646,.277)}; Zr={'A':(.96,.07),'C':(.84,.06)}
def frac(t):
    d=pd.concat([pd.read_parquet(f) for x in t for f in glob.glob(f'../calo/sim/{x}_*.parquet')]); k=d[(d[['g0','g1','g2','g3']].max(axis=1)>.31)&(d[['pL','pR']].max(axis=1)>2.6)&(d.ntrk>=1)]; n=(k.ntrk>=2).sum(); return n/len(k),n**.5/len(k),len(k)
g,l=frac(['gtb','gsd']),frac(['lib']); er=g[0]/l[0]; eer=er*np.hypot(g[1]/g[0],l[1]/l[0]); print('outside gammas 2+ of tracked',g,'library',l,'ratio %.2f +- %.2f'%(er,eer)); X=[]
for a in 'AC':
    for w,i in (('8-12',0),('12-25',2)):
        x=O[(O.arm==a)&(O.win==w)].iloc[0]; c=R[(R.arm==a)&(R.win==w)].iloc[0]; t=(.8*x.rand_indep-x.random)/(x.rand_indep-x.random); v=c.capture+(c.capture_fixed-c.capture)*t/2; sy=abs(c.capture_fixed-c.capture)*max(abs(t),.2)/2+.0; ev=np.hypot(c.err,sy); p=PR[(PR.arm==a)&(PR.source=='captures, library')].iloc[0]; sh=min(1,Y[a][i+1]/Y[a][i]); m=p.with_real*(sh+(1-sh)*er); em=np.hypot(p.with_real_err*(sh+(1-sh)*er),p.with_real*(1-sh)*eer)
        X.append(dict(arm=a,win=w,share12B=c.share12B,data=v,err=ev,library=p.with_real,lib_err=p.with_real_err,ratio=v/p.with_real,r_err=v/p.with_real*np.hypot(ev/v,p.with_real_err/p.with_real),library_share=sh,mixture=m,mix_err=em,ratio_mix=v/m,rm_err=v/m*np.hypot(ev/v,em/m)))
X=pd.DataFrame(X); print(X.round(2).T.to_string()); X.to_csv('r2/q3_final.csv',index=False)
