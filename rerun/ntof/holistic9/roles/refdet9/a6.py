import pandas as pd,numpy as np
o=pd.read_csv('dtfit.csv'); c=pd.read_csv('../close2/capt.csv'); e2=pd.read_csv('../close2/early2.csv'); L={a:e2[(e2.arm==a)&(e2.lo>=25)].real_time.mean() for a in 'AC'}
F={}
for nm in o['shape'].unique():
    for lo,hi in ((8,12),(8,25)):
        s=[]
        for a in 'AC':
            q=e2[(e2.arm==a)&(e2.lo>=lo)&(e2.hi<=hi)]; r=c[(c.arm==a)&(c.lo==lo)&(c.hi==hi)].iloc[0]; z=o[(o.arm==a)&(o['shape']==nm)]; cs=q.cap_share.mean(); R0=q.real_time.mean(); ef=R0/(r.real_time*cs+(1-cs)*L[a])   # effective efficiency from the role's own table
            m=z[(z.lo==8)&(z.hi==12)] if hi==12 else z[z.hi.isin([12,25])]; m=m[~((m.lo==8)&(m.hi==10))]; real=m.real.mean(); er=np.sqrt((m.err**2).sum())/len(m); f=(real/ef-(1-cs)*L[a])/cs; s.append((f,er/ef/cs,r.exp,r.eexp,cs,ef))
        s=np.array(s); rat=s[:,0]/s[:,2]; er=rat*np.hypot(s[:,1]/s[:,0],s[:,3]/s[:,2]); S=s[:,0].sum()/s[:,2].sum(); eS=S*np.hypot(np.hypot(*s[:,1])/s[:,0].sum(),np.hypot(*s[:,3])/s[:,2].sum()); print(f'{nm:30s} {lo}-{hi} per capture A %.2f+-%.2f C %.2f+-%.2f | data/G4 A %.2f+-%.2f C %.2f+-%.2f both %.2f+-%.2f'%(s[0,0],s[0,1],s[1,0],s[1,1],rat[0],er[0],rat[1],er[1],S,eS),'cs,eff',s[:,4:].round(2).tolist())
