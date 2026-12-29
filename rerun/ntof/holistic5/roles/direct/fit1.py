"""fit1.py -- point 1: low (1-2.5) and hard (3-7 MeV) together, P per target, W common, H per target. Data and corrections as ref5a/refit.py. -> fit1.csv"""
import os
os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a'); src=open('joint.py').read().split("for q,qn in")[0]; exec(src); os.chdir('/media/ucla/work/ntof_pass2/holistic5/direct')
K=dict(none=.84,B4C=.83,**{'3He':.97}); KN=dict(none=.81,B4C=.81,**{'3He':.96}); mm=mnew(); ZP=np.load(H3+'ref3/room2/r_224570.npz'); u,v_=np.searchsorted(ZP['TE'],[L0,L1])
Xc={s:{k:(a[X[s]['kind']!=3] if hasattr(a,'__len__') and len(a)==len(X[s]['ms']) else a) for k,a in X[s].items()} for s in X}
def sel(x,h): m=((x['Z']==1)&(x['kind']!=2))==h; return {k:(a[m] if hasattr(a,'__len__') and len(a)==len(x['ms']) else a) for k,a in x.items()}
G={}
for p in PERS:
    for h in(1,0):
        X['tmp']=sel(Xc[p],bool(h)); O=split('tmp',1.); 
        for w,ks in(('low',('soft','step')),('hard',('hard',))): G[p,w,h]=np.array([sum(O[k][i] for k in ks).sum(1) for i in(0,1)])   # [val/var][direct/wand][t]
Ed={}
for s in('E_none','E_3He','E_nopb'):
    X['tmp']=Xc[s]; O=split('tmp',1.)
    for w,ks in(('low',('soft','step')),('hard',('hard',))): Ed[s,w]=[sum(O[k][i] for k in ks).sum((0,1)) for i in(0,1)]
S={'low':((1,2.5),2.80,.24,('soft','step'),(0,6)),'hard':((3,7),3.71,.05,('hard',),(8,24))}; DT={}; SL={}
for w,(E_,b12,lev,ks,(i0,i1)) in S.items():
    for p in PERS:
        a=[D(p,k) for k in ks]; d=sum(x[0] for x in a); v=sum(x[1] for x in a); l=sum(np.diff(np.interp(mm(np.array(E_,float),b,'prod'),ZP['AE'],np.r_[0,np.cumsum(ZP['H_'+b][u:v_].sum(0))]))[0]/float(ZP['Q_'+b[0]]) for b in BARS)
        ee=np.array([ex(x,y) for x,y in zip(T[:-1],T[1:])]); d=d+F[p]*ee*l/ex(ZP['TE'][u],ZP['TE'][v_])-F[p]*ee*29.14*b12-lev*np.diff(T); DT[p,w]=(d,v)
        h=Z[f'D_{p}_0'].sum((0,1)); dn=lambda i:np.mean(h[max(i-1,0):i+1])/.25 if i>0 else h[0]/.25; SL[p,w]=(E_[0]*dn(i0)-E_[1]*dn(i1))/h[i0:i1].sum()
print('slopes dlnN/dln scale',{k:round(float(x),2) for k,x in SL.items()})
print({k:x[0].sum(1).round(0) for k,x in G.items()}); print({k:round(x[0].sum(),1) for k,x in Ed.items()}); print({k:x[0].sum().round(0) for k,x in DT.items()})
def model(x,form,edge,shape):
    P,W,H,g,L=x[0:3],x[3],x[4:7],x[7:10],x[10]; f=mon if shape else np.ones(9); M={}
    for i,p in enumerate(PERS):
        e=edge if edge=='E_nopb' else('E_3He' if p=='3He' else 'E_none'); c=np.array([P[i],W])[:,None]
        for w in('low','hard'):
            h,n=G[p,w,1],G[p,w,0]; Hn=H[i] if(form=='B' or w=='hard') else 1.; hv=np.array([Hn,1. if form=='C' else Hn])[:,None]
            k=(K[p]*h[0]+KN[p]*hv*n[0])*c*f; c0=np.array([1.5,.6])[:,None]; V=((K[p]*c0*f)**2*h[1]+(KN[p]*2.*c0*f)**2*n[1]).sum(0); M[p,w]=((k.sum(0)+L*Ed[e,w][0])*(1+g[i]*SL[p,w]),V+Ed[e,w][1])
    return M
def chi(x,form,edge,shape,q,full=False):
    M=model(x,form,edge,shape); c=((x[7:10]/.025)**2).sum()+((x[10]-1)/.15)**2; o={}
    for k,(m,vm) in M.items(): d,v=DT[k]; z=((d-m)**2/(v+(.03*d)**2+vm))[q]; c+=z.sum(); o[k]=(z.sum(),d/m)
    return (c,o) if full else c
from scipy.optimize import least_squares
def fit(form,edge,shape,q,fix={}):
    free=[i for i in range(11) if i not in fix]; x0=np.array([1.6,2.,1.5,.6,1.2,1.2,1.6,0,0,0,1.]); 
    for i,z in fix.items(): x0[i]=z
    def r(y): 
        x=x0.copy(); x[free]=y; M=model(x,form,edge,shape); return np.concatenate([((DT[k][0]-m)/np.sqrt(DT[k][1]+(.03*DT[k][0])**2+vm))[q] for k,(m,vm) in M.items()]+[x[7:10]/.025,[(x[10]-1)/.15]])
    s=least_squares(r,x0[free]); x=x0.copy(); x[free]=s.x; C=np.linalg.inv(s.jac.T@s.jac); e=np.zeros(11); e[free]=np.sqrt(np.diag(C)); return x,e,2*s.cost
if __name__=='__main__':
    R=[]; nq=6
    for form in'BAC':
        for edge in('lead','E_nopb'):
            for shape in(1,0):
                for q,qn in((slice(3,9),'3.6-20'),(slice(0,9),'1-20')):
                    x,e,c=fit(form,edge,shape,q); n=6*(q.stop-q.start)-7
                    d=[fit(form,edge,shape,q,{4+i:1.})[2]-c for i in range(3)]; d2=fit(form,edge,shape,q,{4:1.,5:1.})[2]-c
                    R.append(dict(form=form,edge=edge,f=shape,bins=qn,chi2=c,ndf=n,**{f'P_{p}':f'{x[i]:.2f}+-{e[i]:.2f}' for i,p in enumerate(PERS)},W=f'{x[3]:.2f}+-{e[3]:.2f}',**{f'H_{p}':f'{x[4+i]:.2f}+-{e[4+i]:.2f}' for i,p in enumerate(PERS)},L=x[10],dH1_none=d[0],dH1_B4C=d[1],dH1_3He=d[2],dH1_noneB4C=d2,g=x[7:10].round(3)))
    R=pd.DataFrame(R); R.to_csv('fit1.csv',index=False); pd.set_option('display.width',330); pd.set_option('display.max_columns',40); print(R.round(1).to_string())
    x,e,c=fit('B','lead',1,slice(3,9)); print({k:(round(a,1),b.round(2)) for k,(a,b) in chi(x,'B','lead',1,slice(3,9),True)[1].items()})
