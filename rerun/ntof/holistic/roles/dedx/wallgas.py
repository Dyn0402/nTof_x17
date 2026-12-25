"""Do events with a large wall signal have two particles in the gas?  Gas charge ratio r against wall amplitude (in units of the group's median), single tracks, own trigger.  If a fraction g of the events has a second MIP on top of the
first, the distribution of r gains g x (two-track shape).  g is fitted from the template: singles at 0.8-1.2 wall MIP, and the sum of two draws from it."""
import pandas as pd,numpy as np
M=pd.read_parquet('trkscint.parquet',columns=['arm','tag','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns','wmax','wg']); M=M[M.wmax>0]; M['l']=np.log((M.x_q_sum+M.y_q_sum)/np.sqrt(1+M.tanx**2+M.tany**2)); M['c']=((M.x_local+200)//8).astype(int)*100+((M.y_local+200)//8).astype(int); E=pd.read_csv('gain_env.csv')[['tag','arm','g']]; M=M.merge(E,on=['tag','arm']); M['h']=M.tanx-(M.arm.map({'A':-.02155,'C':-.11083})+M.arm.map({'A':.00392,'C':.00391})*M.x_local); R=np.random.default_rng(0); out=[]
B=np.linspace(-1.2,2.6,39)
for a in 'AC':
    gm=pd.read_csv(f'gainmap_{a}.csv').set_index('c').iloc[:,0]; d=M[M.arm==a]; d=d.assign(r=d.l-d.g-d.c.map(gm).fillna(0),w=d.wmax/d.wg.map(d[d.t_since_flash_ns>25e6].groupby('wg').wmax.median())); ref=d[(d.t_since_flash_ns>25e6)&d.w.between(.8,1.2)&(d.h.abs()<.15)].r.to_numpy(); s1=np.histogram(ref,B)[0]/len(ref); two=np.log(np.exp(R.choice(ref,400000))+np.exp(R.choice(ref,400000))); s2=np.histogram(two,B)[0]/400000
    for t,(lo,hi) in {'25-76':(25,76),'12-16':(12,16),'8-12':(8,12)}.items():
        for w0,w1 in ((.7,1.2),(1.2,1.6),(1.6,2.4),(2.4,4),(4,20)):
            x=d[d.t_since_flash_ns.between(lo*1e6,hi*1e6)&d.w.between(w0,w1)&(d.h.abs()<.15)].r.to_numpy()
            if len(x)<200: continue
            h=np.histogram(x,B)[0]; e=np.maximum(h,1); D=(s2-s1)*len(x); y=h-s1*len(x); g=(D*y/e).sum()/(D*D/e).sum(); ge=(D*D/e).sum()**-.5; c2=((y-g*D)**2/e).sum()/(len(h)-1); out.append(dict(arm=a,ms=t,w=f'{w0}-{w1}',n=len(x),med=np.median(x)-np.median(ref),g=g,ge=ge*max(1,c2**.5),chi2=c2))
O=pd.DataFrame(out); print(O.round(4).to_string()); O.to_csv('wallgas.csv',index=False)
