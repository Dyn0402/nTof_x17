"""fit.py -- which source group makes the excess: off-capsule capture tracks (4-14 ms) in cells of position and slope (4x2 positions, 4x4 slopes), data against Geant4 templates by source group with free scales >= 0; cell error = statistics of both + 10 % efficiency; position efficiency free per x and per y column (pointing, not shape, decides).  Closure: same fit on Geant4 pseudo-data -> fit.csv"""
import sys,numpy as np,pandas as pd; from scipy.optimize import lsq_linear,minimize; ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; F=sys.argv[1] if len(sys.argv)>1 else 'simtracks.parquet'
S=pd.read_parquet(ME+F); S=S[S.arm.isin([2,3])&S.off&S.t.between(4,14)]; q=pd.read_parquet(ME+'sample.parquet',filters=[('late','=',0)]); q=q[q.off]; T1=pd.read_csv(ME+'table1.csv')
GR={'capsule':'capsule','target holder':'capsule','own chamber':'chambers','other chambers':'chambers','posts, frames':'frames < 1.3 m','around, < 1.3 m':'frames < 1.3 m','air':'hall, air','pipe, floor':'below','below, near':'below','hall, > 1.3 m':'hall, air'}; S['G']=S.grp.map(GR); N=list(dict.fromkeys(GR.values())); XB=np.linspace(-200,200,5); YB=np.array([-200,0,200.]); TB=np.linspace(-.5,.5,5); B=(XB,YB,TB,TB)
H=lambda x,w:np.histogramdd(x,B,weights=w)[0]
def go(a,free=True):
    i={'A':2,'C':3}[a]; d=q[q.arm==a]; X=d[['x_local','y_local','tanx','tany']].to_numpy(); r=T1[(T1.arm==a)&(T1.lo==5)&(T1.hi==8)].iloc[0]
    n4=pd.read_csv(ME+'data1.csv'); n4=n4[(n4.arm==a)&(n4.sel=='off')&(n4.lo>=4)&(n4.hi<=14)&((n4.lo>=8)|(n4.cls=='par'))]; tot=(n4.cap*(n4.hi-n4.lo)).groupby([n4.lo]).mean().sum()
    h,v=H(X,d.W),H(X,d.W**2); k=tot/h.sum(); h,v=h*k,v*k*k; s=S[S.arm==i]; P=[H(s.loc[s.G==g,['X','Y','TX','TY']].to_numpy(),s.wt[s.G==g]) for g in N]; V=[H(s.loc[s.G==g,['X','Y','TX','TY']].to_numpy(),s.wt[s.G==g]**2)+(s.wt[s.G==g]**2).sum()/max(s.wt[s.G==g].sum(),1e-9)*s.wt[s.G==g].sum()/128*.5 for g in N]
    def model(z): f=np.exp(z[:len(N)]); ex=np.exp(np.r_[0,z[len(N):len(N)+3]]); ey=np.exp(np.r_[0,z[len(N)+3:]]); E=ex[:,None,None,None]*ey[None,:,None,None]; return sum(a_*b for a_,b in zip(f,P))*E,sum(a_*a_*b for a_,b in zip(f,V))*E*E
    pen=lambda z:((z[len(N):]/.15)**2).sum()+((z[:len(N)]-np.log(2.4))**2/1.5**2).sum()*.0001+((z[0]-.15)/.2)**2
    def c2(z,h_=h,v_=v): m,mv=model(z); e=v_+mv+(.1*h_)**2+1e-7; u=(h_>0)|(m>0); return ((h_-m)**2/e+np.log(e))[u].sum()+pen(z)
    z0=np.r_[np.full(len(N),np.log(2.4)),np.zeros(4)]; b=[(-5,4)]*len(N)+[(-.6,.6)]*4; o=minimize(c2,z0,method='L-BFGS-B',bounds=b); m,mv=model(o.x); e=v+mv+(.1*h)**2+1e-7; chi=((h-m)**2/e).sum(); 
    # one common factor
    o1=minimize(lambda y:c2(np.r_[np.full(len(N),y[0]),y[1:]]),np.r_[.9,np.zeros(4)],method='L-BFGS-B',bounds=[(-5,4)]+[(-.6,.6)]*4); m1,mv1=model(np.r_[np.full(len(N),o1.x[0]),o1.x[1:]]); chi1=((h-m1)**2/(v+mv1+(.1*h)**2+1e-7)).sum(); print(a,'data',tot.round(3),'G4',{g:p.sum().round(3) for g,p in zip(N,P)},'tracks',[int(s.trig[s.G==g].sum()) for g in N],'\n  one factor',np.exp(o1.x[0]).round(2),'chi2',chi1.round(0),'| free',dict(zip(N,np.exp(o.x[:len(N)]).round(2))),'chi2',chi.round(0),'cells',h.size,'delta -2lnL',round(o1.fun-o.fun,1)); R=[]
    for j,g in enumerate(N):      # only group j scaled, the others at Geant4
        f=lambda y:c2(np.r_[[y[0] if t==j else 0. for t in range(len(N))],y[1:]]); w=minimize(f,np.r_[1.,np.zeros(4)],method='L-BFGS-B',bounds=[(-5,5)]+[(-.6,.6)]*4); R.append(dict(arm=a,group=g,g4=P[j].sum(),free=np.exp(o.x[j]),alone=np.exp(w.x[0]),d2lnL=w.fun-o1.fun)); print('   only',g,'x',np.exp(w.x[0]).round(1),'-2lnL against one factor',round(w.fun-o1.fun,1))
    # profile errors of free fit
    for j,g in enumerate(N):
        y=np.linspace(-3,3.4,33); L=[]; z=o.x.copy()
        for t in y: bb=list(b); bb[j]=(t,t); zz=o.x.copy(); zz[j]=t; L.append(minimize(c2,zz,method='L-BFGS-B',bounds=bb).fun)
        L=np.array(L)-min(L); k_=y[L<1]; R[j]|=dict(lo=np.exp(k_.min()),hi=np.exp(k_.max())); print('   free',g,'68 %%: %.2f - %.2f'%(R[j]['lo'],R[j]['hi']))
    return R
if __name__=='__main__': pd.DataFrame(go('A')+go('C')).to_csv(ME+'fit.csv',index=False)
