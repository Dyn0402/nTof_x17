"""misc.py -- (a) joint test: capsule tracks = C x h(t) x prediction + f x 12B part; (b) size of the compression A2 early/production; (c) flash charge / gain"""
import numpy as np,pandas as pd,sys
c=pd.read_csv('caps.csv'); c=c[(c['var']=='chance off')&(c.cls=='ded+par')&(c.lo>=5)]; print(c[['lo','hi','caps','err','late','pred','ratio']].round(3).to_string())
q=pd.read_csv('comp.csv').query("bars=='all8' and per=='3He' and edge=='lead'"); tq=np.sqrt(q.lo*q.hi); t=np.sqrt(c.lo*c.hi); h=np.interp(t,tq,q.h)
for nm,sh in(('flat ratio',np.ones(len(c))),('ratio x h(t)',h),('hard k(t) shape',np.interp(t,tq,q.k))):
    for lab,pf,mu in(('late exact',1e-6,0),('late +-3%',.03,0),('late -2.5+-1.5% (hard 12B)',.015,-.025)):
        er=np.hypot(c.err,.05*c.caps.clip(lower=0)).to_numpy(); A=np.c_[(sh*c.pred)/er,c.late/er]; y=c.caps/er; A=np.r_[A,[[0,1/pf]]]; Y=np.r_[y,mu/pf]; s,*_=np.linalg.lstsq(A,Y,rcond=None); print(f'{nm:18s} {lab:28s} C {s[0]:.2f} f {s[1]:+.3f} chi2 {((A@s-Y)**2).sum():.1f} / {len(c)-1}')
sys.path.insert(0,'../hard'); from lib import *
def spec(r,b,a,cc): z=np.load(H3+f'ref3/room2/r_{r}.npz'); u,w=np.searchsorted(z['TE'],[a,cc]); return z['AE'],np.r_[0,np.cumsum(z['H_'+b][u:w].sum(0))]
for b in BARS:
    a,p=spec(224570,b,1.0,11.); _,l=spec(224570,b,32.,79.); p=p-l*ex(1.,11.)/ex(32.,79.); _,e=spec(224457,b,1.0,11.); e=e-0
    m=lambda E,per:mv(np.array(E,float),GN[per,b]*P.k[b],P.c[b]*GN[per,b]); out=[]
    Np=lambda x:np.interp(x,a,p); Ne=lambda x:np.interp(x,a,e); r0=(Np(m([4],'prod'))-Np(m([3],'prod')))[0]; r1=(Ne(m([4],'3He'))-Ne(m([3],'3He')))[0]
    for E_ in(4,5,6,6.5,7):
        tail=(p[-1]-Np(m([E_],'prod'))[0])/r0*r1; x=np.interp(e[-1]-tail,e,a); g=np.arange(1,12,.01); out.append(np.interp(x,m(g,'3He'),g)/E_)
    print(b,'energy read in run 224457 / production at 4 5 6 6.5 7 MeV',np.round(out,3))
import os; os.chdir('/home/dylan/PycharmProjects/nTof_x17'); sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/flashlink'); from qv import d,lg
q=d[d.target.eq('3He')&(d.drift_v>=600)&(d.q_per_1e12p_nc>0)].copy(); q['g']=q.q_per_1e12p_nc/np.exp(np.polyval(lg,q.resist_v)); print('e10 per pulse, runs 158/159:',q[q.r.isin([158,159])&q.det.isin(['A','C'])].groupby(['r','det'])[['mean_e10_per_pulse','q_use_nc','q_per_1e12p_nc','resist_v']].mean().round(1).to_string())
for a,v in(('A',540),('C',525)):
    x=q[q.det==a]; w=x[x.resist_v.sub(v).abs()<6]
    for lo,hi in((440,480),(460,510),(480,515),(500,515)): b=x[x.resist_v.between(lo,hi)]; print(a,'reference',lo,hi,'n',len(b),'runs',sorted(b.r.unique())[:9],'ratio %.2f +- %.2f'%(w.g.median()/b.g.median(),w.g.median()/b.g.median()*np.hypot(w.g.std()/max(len(w),1)**.5/w.g.median(),b.g.std()/max(len(b),1)**.5/b.g.median())))
    for r,z in x.groupby('r'):
        if z.resist_v.max()-z.resist_v.min()>25 and len(z)>4: s=np.polyfit(z.resist_v,np.log(z.g),1,cov=len(z)>5); print('   within run',r,'V',z.resist_v.min(),z.resist_v.max(),'d ln(charge/gain)/dV x30 V = %.2f'%(30*(s[0][0] if len(z)>5 else s[0])))
