"""fitcls.py -- weights of the birth classes from the plastic energies of the entry and exit arm (5 x 5 bins, 20-200 mm, no pair region). Late: 12B only. Early: late 12B by lifetime and live time + a photon part (flat 3.5-7.7 MeV) with own weights. -> cache/clsw.json, fitcls.csv"""
import sys,os,json,numpy as np,pandas as pd; sys.argv=['x','20','200']; from contextlib import redirect_stdout; import io
with redirect_stdout(io.StringIO()): exec(open('cmp.py').read())
from scipy.optimize import nnls,minimize
E=np.array([-1,.65,1.6,2.6,4.,99]); K=['pl','wa','li','ls']
def h2(z,w): return np.histogram2d(z.pE_in,z.pE_out,[E,E],weights=w)[0].ravel()
def data(sl):
    x=D[D.inn&D.w.isin(sl)]; u=D[D.off&D.w.isin(sl)]; nc=len(off)*sum(LIVE[s] for s in sl)/BOFF; a,b,c=h2(x,np.ones(len(x))),h2(u,np.ones(len(u))),h2(T,np.ones(len(T))); return a-b*16/450-c*nc/len(T),a+b*(16/450)**2+c*(nc/len(T))**2+(.15*c*nc/len(T))**2
def tmp(f12):
    sp=spec(S['T'].to_numpy(),f12); o=[];v=[]
    for c in ('pl','wa','ll'):
        m=(S.cls.isin(['li','ls']) if c=='ll' else S.cls==c).to_numpy(); w=(S.w0.to_numpy()*S.fl.to_numpy()*sp*np.where(S.cls=='li',2.164/1.62,np.where(S.cls=='ls',.827/.624,np.where(S.cls=='wa',.25/.452,1.))))[m]; h=h2(S[m],w); o.append(h/h.sum()); v.append(h2(S[m],w**2)/h.sum()**2)
        if f12==1.: TOT[c]=w.sum()
    return np.array(o),np.array(v)
TOT={}; t12,v12=tmp(1.); tf,vf=tmp(0.)
def fit(y,e2,t,v,fixed=0,vfix=0):
    p=np.full(len(t),y.sum()/len(t))
    for _ in range(15): s2=np.maximum(e2,3)+(p**2@v)+vfix; A=(t/np.sqrt(s2)).T; p,_r=nnls(A,(y-fixed)/np.sqrt(s2))
    act=p>1e-6; cov=np.zeros((len(p),)*2); cov[np.ix_(act,act)]=np.linalg.inv(A[:,act].T@A[:,act]); return p,np.sqrt(np.diag(cov)),((y-fixed-p@t)**2/s2).sum(),s2
R=[]; y,e2=data((2,)); p,ep,c2,s2=fit(y,e2,t12,v12); exp=np.array([TOT[c] for c in ('pl','wa','ll')]); ec=exp/exp.sum()*p.sum()
cc=((y-ec@t12)**2/s2).sum(); print('late: plastic wall liq+vessel',p.round(0),'+-',ep.round(0),'chi2 %.1f / %d'%(c2,25-3),'| even field x carbon',ec.round(0),'chi2 %.1f'%cc)
y1,e1=data((0,1)); r12=.62*y.sum(); q=p/p.sum()*r12; p1,ep1,c1,_=fit(y1,e1,tf,vf,q@t12,(q**2@v12)); print('early: 12B fixed %.0f; photon part'%r12,p1.round(0),'+-',ep1.round(0),'chi2 %.1f / 22'%c1,'sum',(p1.sum()+r12).round(0),'seen',y1.sum().round(0)); q1=ec/ec.sum()*r12
g=exp/exp.sum()*(y1.sum()-r12); print('  early with carbon weights for both: chi2 %.1f'%(((y1-q1@t12-g@tf)**2/(np.maximum(e1,3)+(q1**2@v12)+(g**2@vf))).sum()))
np.set_printoptions(linewidth=180,suppress=True); print('late data\n',y.reshape(5,5).round(0),'\nfit\n',(p@t12).reshape(5,5).round(0),'\nerr\n',np.sqrt(s2).reshape(5,5).round(0)); print('early data\n',y1.reshape(5,5).round(0),'\nfit\n',(q@t12+p1@tf).reshape(5,5).round(0))
f=lambda a: dict(zip(('pl','wa','ll'),(a/exp/(a[0]/exp[0])).round(4))); json.dump(dict(late=f(p),late_e=(ep/exp/(p[0]/exp[0])).tolist(),early=f(np.where(p1>0,p1,0)) if p1[0]>0 else None,p=p.tolist(),p1=p1.tolist(),r12=r12),open('cache/clsw.json','w')); print('relative to plastic, unit = even field x carbon:',f(p),f(p1) if p1[0]>0 else p1)
