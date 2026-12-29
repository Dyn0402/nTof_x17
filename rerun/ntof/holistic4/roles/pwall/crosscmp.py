"""crosscmp.py -- data / Geant4 of P(wall Y | tag X, plastic Y 3-9 MeV), opposite arms. Data: accidentals (plastic Y from the +100 us control) and cosmics (beam-off trees, mu_ev, scaled by live time) subtracted. Sim: plastic, liquid, vessel by carbon mass. -> cross_cmp.csv"""
import numpy as np,pandas as pd,scint_cal as SC
d=pd.read_parquet('cross_ev.parquet'); d=d[(d.run>=84)&(d.t>25)&(d.t<76)]; L=pd.read_csv('../../holistic2/far/live.csv'); LT=L.live_s.sum(); mu=pd.read_parquet('mu_ev.parquet'); mu=mu[(mu.px>1)&(mu.wx>1)&(mu.E>3)&(mu.E<9)&(mu.Eo<=mu.E)]; T0=35355*.0785; print('live s',LT,'beam-off s',T0)
S=pd.read_csv('cross_sim.csv'); w=dict(plastic=9062.2,liquid=19611,lsvessel=7498.9); S=S[S.cls.isin(w)]; k=S.cls.map(w)/S.N
for c in('n','hit','half','true'): S['w'+c]=S[c]*k
S['v']=S.n*k*k/1.; G=S.groupby(['X','Y'])[['wn','whit','whalf','wtrue','v','n']].sum(); PS=S[S.cls=='plastic'].set_index(['X','Y']); R=[]
OP=[('A','C'),('C','A'),('B','D'),('D','B')]
def acc(q,Y): # control plastic above 3 MeV (bar 1 curve) without knowing the bar
    e=SC.plastic_MeV(q.cp.to_numpy(),Y+'1')[0]; return ((e>3)&(e<9)).mean()
for X,Y in OP:
    a=d[(d.X==X)&(d.Y==Y)]; q=a[(a.EY>3)&(a.EY<9)]; m=mu[(mu.X==X)&(mu.Y==Y)]; f=LT/T0*.93; n,h,hf=len(q),(q.wY>1).sum(),(q.wY>.5).sum(); cn,ch,cf=len(m)*f,(m.wy>1).sum()*f,(m.wy>.5).sum()*f
    P=(h-ch)/(n-cn); Ph=(hf-cf)/(n-cn); e=np.sqrt(h*(n-h)/n+f*f*len(m)*.1)/(n-cn); g=G.loc[(X,Y)]; ps=g.whit/g.wn; es=(ps*(1-ps)/g.n)**.5
    R.append(dict(tag=X,probe=Y,n=n,cosm=cn,P=P,e=e,P_nosub=h/n,Phalf=Ph,sim=ps,e_sim=es,sim_half=g.whalf/g.wn,sim_plastic=PS.loc[(X,Y)].hit/PS.loc[(X,Y)].n,ratio=P/ps,e_r=P/ps*np.hypot(e/P,es/ps),ratio_half=Ph/(g.whalf/g.wn),acc_plastic=acc(q,Y),dt16=np.percentile(q.dp.dropna(),16),dt84=np.percentile(q.dp.dropna(),84)))
R=pd.DataFrame(R); W=1/R.e_r**2; R.to_csv('cross_cmp.csv',index=False); print(R.round(3).to_string()); print('mean ratio %.3f +- %.3f chi2 %.1f/3; half-edge %.3f'%((W*R.ratio).sum()/W.sum(),W.sum()**-.5,(W*(R.ratio-(W*R.ratio).sum()/W.sum())**2).sum(),(W*R.ratio_half).sum()/W.sum()))
o=d[[(x,y) in OP for x,y in zip(d.X,d.Y)]&(d.EY>3)&(d.EY<9)]; print('dt distribution hit / miss (both ends of T)'); 
for h in(True,False): z=o[(o.wY>1)==h]; print(h,np.histogram(z.dp+0*z.dp,np.arange(-30,31,4))[0], 'E',np.percentile(z.EY,[10,50,90]).round(1))
for lo,hi in((25,40),(40,55),(55,76)): z=o[(o.t>=lo)&(o.t<hi)]; print(lo,hi,len(z),(z.wY>1).mean().round(3))
print(o.assign(m=o.wY<=1).pivot_table(index=['Y','bY'],columns='gX',values='m',aggfunc=['mean','size']).round(3).to_string())
