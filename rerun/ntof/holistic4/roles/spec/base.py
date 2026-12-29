"""base.py -- data/simulation per leading bar in energy bands with the tables of xs (new scale), outside share .186, half by half. -> base.csv"""
from sl import *
EB=np.array([3.3,3.7,4.1,4.5,5,5.5,6,6.5,7,8,10]); R=[]
for w in('field','fit'):
  den=0.;tot=0.;rows={}
  for b in BARS:
    p=NEW.loc[b,['k','c','a','b']].to_numpy(float); r=S.P.loc[b]; S.P=NEW; ed=S.plastic_mV(EB,b)
    for t in['drawn','B2']+list(W0['field']): rows[t,b]=srow(t,b)
  # total hardware normalisation of the outside: from xs/shares (counts at hw edges = share x data)
  for half in(0,1):
    dn={b:dsel(b,half) for b in BARS}; hwd=sum((len(d[d>=EDG[b]])-f*len(c[c>=EDG[b]]))/q/TF() for b,(d,c,f,q) in dn.items()); hwo=sum(W0[w][t]*(resp(rows[t,b][0],rows[t,b][1],*NEW.loc[b,['k','c','a','b']].to_numpy(float))>=EDG[b]).sum()/rows[t,b][2] for b in BARS for t in W0[w])
    fo=.186*hwd/hwo
    for b in BARS:
        p=NEW.loc[b,['k','c','a','b']].to_numpy(float); ed=S.plastic_mV(EB,b); d,c,f,q=dn[b]; hd=np.histogram(d,ed)[0]; hc=np.histogram(c,ed)[0]; y=(hd-f*hc)/q/TF(); v=(hd+f*f*hc)/(q*TF())**2; o=fo*sum(W0[w][t]*acc_lead(t,b,ed,p,rows[t,b]) for t in W0[w])
        for cs in('drawn','B2'):
            m=acc_lead(cs,b,ed,p,rows[cs,b])
            for i in range(len(EB)-1): R.append(dict(w=w,half=half,case=cs,bar=b,lo=EB[i],y=y[i],ey=v[i]**.5,out=o[i],acc=m[i],nsim=m[i]*rows[cs,b][2]/KW,N=(y[i]-o[i])/m[i],eN=(v[i]+0)**.5/m[i]))
R=pd.DataFrame(R); R.to_csv('base.csv',index=False)
for w in('field','fit'):
    x=R[(R.case=='drawn')&(R.w==w)]; n0=x[x.lo.between(3.3,4.6)].groupby(['bar','half']).apply(lambda g:(g.y-g.out).sum()/g.acc.sum(),include_groups=False)
    for h in(0,1): t=x[x.half==h].assign(r=lambda g:g.N/[n0[b,h] for b in g.bar]); print(w,'half',h,'decays rel. to 3.3-5 MeV'); print(t.pivot(index='bar',columns='lo',values='r').assign(n0=[n0[b,h] for b in BARS]).round(3).to_string())
    print((x.assign(r=x.eN/x.N)).groupby('lo').r.mean().round(3).to_dict(),'out share',(x.groupby('lo').out.sum()/x.groupby('lo').y.sum()).round(3).to_dict())
