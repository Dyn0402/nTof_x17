from p1 import *; import io,contextlib
s=s[(s.h1.abs()<60)&s.cl2.abs().lt(.45)&s.ch2.abs().lt(.45)].copy(); print('c1<20,|h1|<60,chord<.45:',len(s),'off',s.off.sum(),'side >.2',(s.ru2.abs()>.2).sum(),'good',s.good.sum())
O_=dict(A=(1,2.8),C=(-1,3.2),D=(-1,4.0))
def pg(q,t,sig,lev=L):
    sg=q.arm2.map(lambda a:O_[a][0]).to_numpy(); of=q.arm2.map(lambda a:O_[a][1]).to_numpy(); u=sg*(q.ul2+lev*t)-of; g=q.g2.to_numpy(int); u=np.asarray(u,float); lo=-225+100*g; return .97*(ndtr((lo+100-u)/sig)-ndtr((lo-u)/sig))+.03/4
def mix(q,sig,nm):
    a,b=pg(q,q.tl2,sig),pg(q,q.cl2,sig); F=np.linspace(0,1,201); l=np.array([np.log((1-f)*a+f*b).sum() for f in F]); ok=F[l>l.max()-.5]; o2=F[l>l.max()-2]; print('  %-28s n %4d sig %d: share following the capsule line %.2f [%.2f,%.2f], 95%% < %.2f; lnL(all measured)-lnL(all chord) %.1f; group matches measured/chord: %d/%d of %d where they differ'%(nm,len(q),sig,F[l.argmax()],ok.min(),ok.max(),o2.max(),l[0]-l[-1],*mt(q)))
def mt(q):
    f=lambda t:np.clip(np.floor((q.arm2.map(lambda a:O_[a][0])*(q.ul2+L*t)-q.arm2.map(lambda a:O_[a][1])+225)/100),0,3); a,b=f(q.tl2),f(q.cl2); d=a!=b; return ((a==q.g2)&d).sum(),((b==q.g2)&d).sum(),d.sum()
if __name__=='__main__':
    z=(s.doca<20)&(s.vy.abs()<45)&s.vax.between(60,150)
    for nm,k in (('off',s.off),('side residual > .2',s.ru2.abs()>.2),('side residual > .3',s.ru2.abs()>.3),('side .1-.2',s.ru2.abs().between(.1,.2)),('ring 60-150 pairs',z),('off A',s.off&(s.arm2=='A')),('off C',s.off&(s.arm2=='C')),('off D',s.off&(s.arm2=='D'))):
        for sig in (15,25,35): mix(s[k&s.g2.notna()],sig,nm)
    for c in ('mv2','q_rel2','ends','dl'):
        for i,b in enumerate(('low','high')): v=s[c].astype(float); k=(v>v.median())==bool(i); mix(s[k&(s.ru2.abs()>.2)],25,'side>.2 '+c+' '+b)
