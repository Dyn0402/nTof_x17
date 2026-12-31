import pandas as pd,numpy as np,sys,os
from scipy.stats import chi2 as C2
R=pd.read_csv('slope.csv'); XC={'A':5.4,'C':26.1,'D':19.0}; LV={'A':249.1,'C':230.1,'D':253.9}; al=[]
def wl(J,y,e): V=np.linalg.inv((J/e[:,None]).T@(J/e[:,None])); c=V@(J.T@(y/e**2)); return c,V,(((y-J@c)/e)**2).sum()
for a in 'ACD':
    z=R[R.arm==a]; x,y,e=z.x.to_numpy(),z['diff'].to_numpy(),z.err.to_numpy(); o=np.ones(len(x)); l=x/100; 
    for n,J in (('constant',np.c_[o]),('line',np.c_[o,l]),('step at x=0',np.c_[o,x>0]),('step at normal incidence',np.c_[o,x>XC[a]]),('line+step0',np.c_[o,l,x>0])): c,V,ch=wl(J.astype(float),y,e); print(a,n,'chi2 %.1f/%d p %.1e'%(ch,len(x)-J.shape[1],C2.sf(ch,len(x)-J.shape[1])),np.round(c[1:],2),np.round(np.sqrt(np.diag(V))[1:],2))
    c,V,ch=wl(np.c_[o,l],y,e); print('   leave one bin out: mm',[round(wl(np.c_[o,l][np.arange(len(x))!=i],y[np.arange(len(x))!=i],e[np.arange(len(x))!=i])[0][1]*LV[a]/100,1) for i in range(len(x))])
os.chdir('cb'); sys.path.insert(0,'.')
from cm import *
p=mup()
for a in 'AC':
    x=p['x_local'+a].to_numpy(float); t=p['tanx'+a].to_numpy(float); r=p['rx'+a].to_numpy(float)/1e3; s=p['sx'+a].to_numpy(float); r=np.sign(np.corrcoef(s,t)[0,1])*r; T=t-r; y=p['y_local'+a].to_numpy(float); k=(abs(x)<95)&(y>-125)&(y<60)&(abs(r)<.06)&(abs(T)<.4)
    if a=='C': k&=~((x>6)&(x<56))
    for n,q in (('all',k),('pointing <60 mm',k&(abs(x-LV[a]*T-XC[a])<60))):
        J=np.c_[np.ones(q.sum()),x[q]/100,(x[q]/100)**2,T[q]>0]; u=-LV[a]*r[q]; c,V,ch=wl(J,u,np.ones(len(u))*u.std()); print(a,'muons',n,q.sum(),'step at tan=0 %.2f+-%.2f mm'%(c[3],V[3,3]**.5),'| simple difference x side %.2f+-%.2f mm'%(u[x[q]>XC[a]].mean()-u[x[q]<XC[a]].mean(),u.std()*np.hypot((x[q]>XC[a]).sum()**-.5,(x[q]<XC[a]).sum()**-.5)))
