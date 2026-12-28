"""sysfit.py -- source fit under different assumptions, and tests with quantities that are NOT in the fit: |s| spectrum of all tracks, tracks per trigger, non-capsule trigger share (15.4+-1.4+-2 % targets, 14.3+-2.2 % two arms).  -> sysfit.csv, sspec.csv"""
import sys; sys.argv=['fit.py','man.csv']; import numpy as np,pandas as pd,pickle,fit as F
from scipy.optimize import least_squares
L4='ABCD'; X=F.X; trig=lambda o:(o[-1] if o.startswith('exit') else o[-2] if o.startswith('entry') else None)
def go(h='even',own=.15,cls=.15,tail=1.,arm=False,srcs=None,ties=None,armsrc=None,zero=False,inw=None):
    ss=srcs or F.src; v,e=F.dat(h); T=np.array([x for a in 'ACD' for x in F.T0[a]]); n=len(ss) if ties is None else 1+len(ties); sc=np.array([3e7]+[4e6]*(n-1)); U=np.ones(4)
    if inw:
        for i,o in enumerate(F.obs):
            if '_in_' in o: d=v[i]*(inw-1); v[i]+=d; v[F.obs.index(o.replace('_in_','_out_'))]-=d
    def parts(q): p=q[:n]*sc; return (p,ss) if ties is None else (np.r_[p[0],sum(p[1+i]*np.array(w[1:]) for i,w in enumerate(ties))],ss)
    def model(q):
        p,s=parts(q); y,es=F.pred(p,q[n:n+6],s); k=q[n+6:] if arm else U
        f=np.array([k[L4.index(o[-1])] if o.startswith('own') else k[L4.index(trig(o))] if trig(o) else (k[L4.index(o[-1])]*k[L4.index(o[-2])])**.5 if o.startswith('both') else 1. for o in F.obs]); y=y*f
        st=np.array([sum((a*F.ge(z,o))**2 for a,z in zip(p,s))**.5 if o[0]!='f' else b/1 for o,b in zip(F.obs,es)]); return y,np.hypot(np.where([o[0]!='f' for o in F.obs],st,es),np.array([own*a if o.startswith('own') else cls*a if o[0]!='f' else 0. for o,a in zip(F.obs,y)]))
    q=np.r_[1.2,np.ones(n-1),T,[1.]*4*arm]
    for _ in range(6):
        _,es=model(q); res=lambda q:np.r_[(v-model(q)[0])/np.hypot(e,es),(q[n:n+6]-T)/(F.NT*tail),(q[n+6:]-1)/.15 if arm else []]; R=least_squares(res,q,bounds=(np.zeros(len(q)),np.inf),x_scale=np.r_[np.ones(n),F.NT,[.1]*4*arm]); q=R.x
    p,s=parts(q); cv=np.linalg.pinv(R.jac.T@R.jac)[:n,:n]*np.outer(sc,sc); return dict(chi2=2*R.cost,p=p,s=s,cv=cv,tl=q[n:n+6],k=q[n+6:],y=model(q)[0],es=es,v=v,e=e)
def shares(r):
    o={}
    for a in 'ACD':
        t={s:x*(F.g(s,'trk_in_'+a)+F.g(s,'trk_out_'+a)) for s,x in zip(r['s'],r['p'])}; tt=sum(t.values()); o.update({f'trk_{s}_{a}':t[s]/tt for s in t if s!='caps'})
        for s,x in zip(r['s'],r['p']):
            if s!='caps': o[f'far_{s}_{a}']=x*sum(F.g(s,f'{f}_{d}_{a}') for f in('f60','f100') for d in('in','out'))/tt
        i=2*'ACD'.index(a); o[f'far_caps_{a}']=(r['tl'][i]+r['tl'][i+1])*t['caps']/tt
    own={a:sum(x*F.g(s,'own_'+a) for s,x in zip(r['s'],r['p'])) for a in L4}; o['noncaps_trig']=np.mean([1-r['p'][0]*F.g('caps','own_'+a)/own[a] for a in L4])
    for s,x in zip(r['s'],r['p']): o['dec_'+s]=x
    o['chi2']=r['chi2']; return o
if __name__=='__main__':
    ca=dict(plastic=9.06,wall=2.27,liquid=27.1/1.38,chamber=.67); ss=F.src   # liquid column already holds liquid + .383 vessel per liquid decay
    ca['liquid']=19.6; t1=[0]+[ca[s]/9.06 for s in ss[1:]]; t2=[[0]+[(ca[s]/9.06 if s!='chamber' else 0) for s in ss[1:]],[0]+[float(s=='chamber') for s in ss[1:]]]; V={'base':{},'odd runs':dict(h='odd'),'arm factors free':dict(arm=True),'tail prior x2':dict(tail=2.),'class error 25 %':dict(cls=.25),'inward x0.7':dict(inw=.7),'inward x1.3':dict(inw=1.3),'no chamber':dict(srcs=[s for s in ss if s!='chamber']),'no wall':dict(srcs=[s for s in ss if s!='wall']),'no plastic':dict(srcs=[s for s in ss if s!='plastic']),'carbon, one scale':dict(ties=[t1]),'carbon + free chamber':dict(ties=t2),'carbon + free chamber, inward x1.3':dict(ties=t2,inw=1.3),'carbon + free chamber, inward x0.7':dict(ties=t2,inw=.7)}
    R=[]
    for n,k in V.items(): r=go(**k); R.append(dict(fit=n,**shares(r))); 
    R=pd.DataFrame(R).set_index('fit'); R.to_csv('sysfit.csv'); print(R[['chi2','noncaps_trig']+[c for c in R if c.startswith('dec')]].to_string(float_format='%.3g')); print(R[[c for c in R if c[:3]=='far' ]].multiply(100).round(2).T.to_string()); print(R[[c for c in R if c[:3]=='trk' ]].multiply(100).round(2).T.to_string())
    b=go(); print('base errors',(np.diag(b['cv'])**.5).round(-3)); d=pd.DataFrame(dict(obs=F.obs,v=b['v'],fit=b['y'],pull=(b['v']-b['y'])/np.hypot(b['e'],b['es']))); print(d.round(4).to_string()); af=go(arm=True); print('arm factors',af['k'].round(3)); vo,eo=F.dat('odd'); f=.8233; f=vo[:4].sum()/b['v'][:4].sum(); sc=np.array([1 if o[0]=='f' else f for o in F.obs]); print('odd chi2 of the even fit %.1f / %d'%((((vo-b['y']*sc)/np.hypot(eo,b['es']*sc))**2).sum(),len(vo)))
    # |s| spectrum, odd runs, not in the fit in this form
    LT=pd.read_csv('live.csv').live_s.sum(); OW={'A':.74,'C':.78,'D':.77}; fr=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/far/cache/own_trg.csv'); fr=fr[(fr.run//2)%2==1].n.sum()/fr.n.sum(); O=[]; E=np.arange(-300,301,20)
    H={s:{a:np.zeros(30) for a in 'ACD'} for s in F.S}
    for o in F.Z:
        for a in 'ACD': H[o['src']][a]+=np.array(o['hist_'+a])
    for a in 'ACD':
        q=pd.read_parquet(f'/media/ucla/work/ntof_pass2/holistic2/far/cache/base_{a}.parquet',columns=['s','ms','own','run']); q=q[q.own&(q.ms<74)&((q.run//2)%2==1)]; c=pd.read_parquet(f'/media/ucla/work/ntof_pass2/holistic2/far/cache/off_trk_{a}.parquet',columns=['s']); h=np.histogram(q.s,E)[0]; hc=np.histogram(c.s,E)[0]/(300.6*633)*LT*fr*OW[a]; N=len(q)-len(c)/(300.6*633)*LT*fr*OW[a]; T=sum(x*(F.g(s,'trk_in_'+a)+F.g(s,'trk_out_'+a)) for s,x in zip(b['s'],b['p'])); fold=lambda z:(z+z[::-1])[15:]
        r=pd.DataFrame(dict(arm=a,lo=np.arange(0,300,20),data=fold(h-hc)/N,e=np.sqrt(fold(h)+(.08*fold(hc))**2)/N))
        for s,x in zip(b['s'],b['p']):
            z=H[s][a]/F.ND[s]+(7.5/19.6*H['lsvessel'][a]/F.ND['lsvessel'] if s=='liquid' else 0); r[s]=fold(x*z)/T
        r['non_caps']=r[[s for s in b['s'] if s!='caps']].sum(axis=1); O.append(r)
        eff={'A':.904,'C':.834}.get(a); 
        if eff: own=sum(x*F.g(s,'own_'+a) for s,x in zip(b['s'],b['p'])); print(a,'tracks per own trigger predicted %.3f (reconstruction %.3f), capsule only %.3f'%(eff*T/own,eff,eff*F.g('caps','trk_out_'+a)/F.g('caps','own_'+a)))
    O=pd.concat(O); O.to_csv('sspec.csv',index=False); print((O[O.lo>=60].set_index(['arm','lo'])*1e4).round(1).to_string()); print(pd.read_csv('trk_frac.csv').groupby('arm').frac.mean())
