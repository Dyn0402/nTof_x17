"""dream.py -- cross-check with DREAM tracks of A and C within 40 mm of the capsule; one track per trigger and arm; live fraction from trigger/livetime_sub.csv (runs >= 84)"""
from fit import *
d=pd.read_parquet('dream_tracks.parquet'); d=d[(d.dca_source_mm.abs()<40)&(d.low_charge!=True)].drop_duplicates(['run','subrun','tag','event_id','arm'])
L=pd.read_csv('../../holistic/trigger/livetime_sub.csv'); L['rn']=L.run.str[4:].astype(int); L=L[(L.rn>=84)&(L.lo>=14)]; g=L.groupby(['lo','hi'])[['ms_total','live_ms','k_live','k_all']].sum().reset_index(); g['f']=g.k_all/(g.k_live/g.live_ms*g.ms_total); g['ef']=1/g.k_live**.5; print(g[['lo','f','ef']].T.round(3).to_string()); T=np.r_[g.lo,g.hi.iloc[-1]]
def ft(sel,lab,t0,n=None,const=None,ef=True):
    k=T[:-1]>=t0; Tk=np.r_[T[:-1][k],T[-1]]; h=np.histogram(d.t[sel],T)[0][k]; f=g.f.values[k]; s=np.sqrt(h+(h*g.ef.values[k])**2)
    fr=[0,1]+([2] if const is None else [])+([3] if n else [])
    def mu(p): return (p[0]*h.sum()/f.mean()*P(Tk,p[1]*29)/P(Tk,29.).sum()+abs(p[2])*np.diff(Tk)*h.sum()/2e3+(abs(p[3])*tail(Tk,n,Tk[0])*h.sum()/2e3 if n else 0))*f
    p0=np.array([1,1,.3 if const is None else const,.5 if n else 0.])
    def res(x): p=p0.copy(); p[fr]=x; return (mu(p)-h)/s
    o=least_squares(res,p0[fr],diff_step=1e-4); C=np.linalg.inv(o.jac.T@o.jac); print(f"{lab:26s} from {t0} tail n {n} const {'free' if const is None else 'zero'}: tau(blind) {bl(o.x[1]*29):.2f} +- {C[1,1]**.5*29:.2f} chi2 {2*o.cost:.1f}/{len(h)-len(fr)} N {h.sum()} p {np.delete(o.x,1).round(3)}"); return o.x[1]*29,C[1,1]**.5*29,(abs(o.x[2])*(Tk[-1]-Tk[0])/2e3,C[2,2]**.5*(Tk[-1]-Tk[0])/2e3) if const is None else (0,0)
A=d.arm=='A'; al=A|True
if __name__=='__main__':
    for lab,s in(('A+C',al),('A',A),('C',~A)):
        for t0 in(25,32,40): ft(s,lab,t0); ft(s,lab,t0,const=0.)
        ft(s,lab,25,n=5.)
    a=ft(al,'A+C',25); b=ft(al,'A+C',25,n=4.); A_=ft(A,'A',25); C_=ft(~A,'C',25); print('constant, share of the tracks',a[2],'A',A_[2],'C',C_[2]); pd.DataFrame([dict(tau=a[0],stat=a[1],tail=abs(b[0]-a[0]),err=(a[1]**2+(b[0]-a[0])**2)**.5,A=A_[0],eA=A_[1],C=C_[0],eC=C_[1],const=a[2][0],econst=a[2][1])]).to_csv('dream_final.csv',index=False)
