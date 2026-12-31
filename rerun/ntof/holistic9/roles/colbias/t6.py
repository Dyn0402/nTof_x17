"""t6.py -- cols.csv: medians by 5 mm column for the figures: electrons, simulation (all samples of pointing, weights of the corrected beam place ignored), muons; and the centres"""
from cm import *
p=pd.read_parquet('mup.parquet'); O=[]; S0=pd.read_parquet(H8+'pointing/sim.parquet'); S0=S0[(S0.tur.abs()<.5)&(S0.tvr.abs()<.5)]
def wq(v,w): i=np.argsort(v); v,w=np.asarray(v)[i],np.asarray(w)[i]; return np.interp(.5,(np.cumsum(w)-.5*w)/w.sum(),v)
for a,o in(('A','C'),('C','A'),('D',None)):
    d=el(a); m0=np.median(d.u); c=np.median(d.u[(d.u-m0).abs()<60]); d=d[(d.u-c).abs()<60]; s=S0[S0.a==a].copy(); s['u']=s.xm-D0[a]*s.tur; cs=np.median(s.u); s=s[(s.u-cs).abs()<60]; print(a,'centre data %.2f, sim %.2f, sim corrected beam %.2f'%(c,s.u.median(),wq(s.u,s.wt)))
    if o: q=p[(p['rx'+o].abs()<50)&(p['ry'+o].abs()<50)&(p['ry'+a].abs()<60)&(p['rx'+a].abs()<100)]
    for lo in range(-120,120,5):
        z=d.u[d.x_local.between(lo,lo+5)]; y=s.u[s.xm.between(lo,lo+5)]; r=dict(arm=a,x=lo+2.5,n=len(z),data=z.median()-c if len(z)>200 else np.nan,sim=y.median()-cs,esim=1.25*r68(y)/len(y)**.5)
        if o: m=q['rx'+a][q['x_local'+a].between(lo,lo+5)]; r.update(mu=m.median() if len(m)>20 else np.nan,emu=1.25*r68(m)/max(len(m),1)**.5,nmu=len(m))
        O.append(r)
pd.DataFrame(O).round(3).to_csv('cols.csv',index=False)
