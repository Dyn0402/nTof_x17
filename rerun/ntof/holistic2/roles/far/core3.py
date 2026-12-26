"""core3.py -- (d) variance budget of the core.  Simulation: s68^2(KE) = source^2 + k*<1/(beta p)^2> per arm.  Data: extra variance sigma^2(P) = c + (f-1)*scatter^2(P); resolution from muons (tan-weighted), map from core2."""
import numpy as np,pandas as pd; from core import *
rob=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2; C=pd.read_csv('core.csv'); M=pd.read_parquet('cache/muAC.parquet'); O=[]
Pb=((3,3.7),(3.7,4.5),(4.5,5.5),(5.5,7),(7,10)); map_={'A':2.7,'C':2.8,'D':2.1}
for a in 'ACD':
    z=Z[Z.a=='ABCD'.index(a)]; T_=z.ke0; ib2=((T_+.511)/(T_**2+2*T_*.511))**2; z=z.assign(ib2=ib2); b=np.quantile(z.ke0,np.linspace(.02,.98,9)); y=[];x=[]
    for i in range(8): q=z[z.ke0.between(b[i],b[i+1])]; x.append(q.ib2.mean()); y.append(rob(q.s)**2)
    k,w2=np.polyfit(x,y,1); print(a,'sim: source part %.1f mm; scatter part at P bins'%w2**.5,end=' ')
    S=np.array([z[z.P.between(*p)].ib2.mean()*k for p in Pb]); print(np.sqrt(S).round(1)); sg=C[(C.arm==a)&C['sample'].str.startswith('P ')].sigma_mm.to_numpy(); n=C[(C.arm==a)&C['sample'].str.startswith('P ')].n.to_numpy(); e=2*sg*np.maximum(.25,sg*3/np.sqrt(n)); A=np.c_[np.ones(5),S]; cv=np.linalg.inv((A/e[:,None]).T@(A/e[:,None])); p=cv@((A/e[:,None]).T@(sg**2/e))
    if a!='D':
        tl=(M.p0_xA-M.p0_xC)/(M.p0_zA-M.p0_zC); t=np.abs(data(a).tanx); w=np.histogram(t,[0,.1,.2,.35,.5])[0]/len(t); r=240*np.sqrt(sum(w[i]*rob(M['r'+a][tl.abs().between(l,h)])**2 for i,(l,h) in enumerate(((0,.1),(.1,.2),(.2,.35),(.35,.5)))))
    else: r=np.nan
    left=p[0]-r**2-map_[a]**2 if a!='D' else np.nan; print('   data: constant extra %.1f+-%.1f mm (variance %.0f), scattering variance x %.2f+-%.2f; resolution %.1f, map %.1f -> unexplained constant variance %.0f+-%.0f mm2'%(max(p[0],0)**.5,cv[0,0]**.5/2/max(p[0],1)**.5,p[0],1+p[1],cv[1,1]**.5,r,map_[a],left,cv[0,0]**.5)); O.append(dict(arm=a,source_sim=w2**.5,const=p[0],econst=cv[0,0]**.5,scat=1+p[1],escat=cv[1,1]**.5,res=r,map=map_[a],left=left))
pd.DataFrame(O).round(2).to_csv('core3.csv',index=False)
