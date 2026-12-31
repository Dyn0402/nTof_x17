from lib import *
d=load(True); print('muon sample',len(d),d.groupby('arm').size().to_dict(),'pulse within 90 s',((d.since<90)|(d.next<90)).mean()); 
print(d.groupby(d.run).agg(n=('u','size'),t0=('u','min'),t1=('u','max'),q=('ly','median')).head(3))
d=d[(d.since>90)&(d.next>90)]; d=norm(d)
g=np.diff(T); J=[j for j in np.where((g>1.5*3600)&(T[:-1]>1.785e9))[0]]; ed=[0,.7,1.5,3,5,8,12,17,23]
out=[]
for a in 'ACD':
    for j in J:
        q=d[(d.arm==a)&(d.u>T[j])&(d.u<T[j+1])]; h=(q.u-T[j])/3600; row=[]
        for l,u in zip(ed[:-1],ed[1:]):
            z=q[(h>=l)&(h<u)]
            if len(z)<150: continue
            p=.0055*z.P.mean(); r=[]
            for v in('rx','ry','lx','ly'): m,e=med(z[v]); r+=[m+p,e]
            out.append((a,pd.Timestamp(T[j],unit='s').strftime('%d%b %H'),(h[(h>=l)&(h<u)]).mean(),len(z),*r)); 
o=pd.DataFrame(out,columns='arm pause h n rx erx ry ery lx elx ly ely'.split()); o.to_csv('mu_pauses.csv',index=False)
for (a,p),q in o.groupby(['arm','pause'],sort=False):
    if len(q)<2: continue
    z=q.iloc[0]; print(a,p,'h',q.h.round(1).tolist(),'x',(q.rx-z.rx).round(3).tolist(),'y',(q.ry-z.ry).round(3).tolist(),'| raw y',(q.ly-z.ly).round(3).tolist(),'e',q.ery.max().round(3))
