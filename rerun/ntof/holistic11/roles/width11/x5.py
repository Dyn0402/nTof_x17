"""x5.py -- the column test made robust (chosen AFTER x4 showed that V near 0 is unstable): error floor = spread of the splits of x4, edge columns with a bad shape fit (chi2/ndf > 1.45) dropped. -> x5.csv"""
import numpy as np,pandas as pd,itertools; from scipy.stats import chi2 as X2
C=pd.read_csv('cols.csv').merge(pd.read_csv('x4.csv').rename(columns=dict(lo='lo2',hi='hi2')),on=['arm','lo2','hi2']).merge(pd.read_csv('a4_cells.csv').query("by=='x'")[['arm','lo2','hi2','chi2','ndf','S']],on=['arm','lo2','hi2']); sp=C[['even','odd','E3-4.5','E4.5-9']]; C['fl']=(sp.sub(C['all'],axis=0)**2).mean(axis=1)**.5; C['red']=C.chi2/C.ndf; C['E']=np.hypot(C.e,C.fl); print(C[['arm','lo2','hi2','V','e','fl','E','red']].round(1).to_string()); O=[]
for sel,g in(('all columns',C),('good shape',C[C.red<1.45]),('good shape, without A 0..15 and D -20..0',C[(C.red<1.45)&~((C.arm=='A')&(C.lo2==0))&~((C.arm=='D')&(C.lo2==-20))])):
    th=np.arctan(g.t); c,s=np.cos(th),np.sin(th); D=(g.arm=='D').to_numpy(); K=np.stack([(g.arm==a)*1. for a in 'ACD'],1)
    for nm in('one constant','constant per chamber','scattering','any source'):
        B=[]
        for sg in itertools.product((1,-1),repeat=2):
            q=np.where(g.arm=='A',1,np.where(g.arm=='C',*[sg[0],sg[1]])); X={'one constant':np.ones((len(g),1)),'constant per chamber':K,'scattering':g[['S']].to_numpy(float),'any source':np.c_[np.where(D,s**2,c**2),np.where(D,c**2,s**2),2*s*c*q]}[nm]; M=X/g.E.to_numpy()[:,None]; y=(g.V/g.E).to_numpy(); p=np.linalg.lstsq(M,y,rcond=None)[0]; B.append((((y-M@p)**2).sum(),p))
        x2,p=min(B,key=lambda b:b[0]); n=len(g)-X.shape[1]; O.append((sel,nm,x2,n,X2.sf(x2,n),np.round(p,2)))
O=pd.DataFrame(O,columns='columns cause chi2 ndf p par'.split()); O.to_csv('x5.csv',index=False); print(O.to_string())
C[['arm','lo2','hi2','t','V','e','fl','E','red']].to_csv('cols_robust.csv',index=False)
k=lambda a,lo:(lambda g:((g.V/g.E**2).sum()/(1/g.E**2).sum(),(1/g.E**2).sum()**-.5))(C[(C.arm==a)&C.lo2.isin(lo)&(C.red<1.45)]); print('C -45..0',k('C',[-45,-20]),'C 50..95',k('C',[50,72]),'A -45..0',k('A',[-45,-20]),'A 15..95',k('A',[15,50,72]))
