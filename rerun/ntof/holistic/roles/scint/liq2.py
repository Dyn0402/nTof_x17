"""Liquids for 12B triggers (25-79 ms) against simulated deposits; cosmics from beam-off. -> liq_summary.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob
from offl import off
R=pd.read_parquet('liq_coinc.parquet'); O,expo=off(); O=pd.DataFrame.from_records(O); nb=sum(len(pd.read_parquet(f)) for f in glob.glob('pulses/*_bunch.parquet')); fo=nb*54/expo; S=pd.concat([pd.read_parquet(f) for f in glob.glob('../calo/sim/b12m*.parquet')]); S['A']=S.arm.map({0:3,1:1,2:0,3:2})
K=pd.read_csv('plastic_response.csv').set_index('bar'); L=pd.read_csv('escale_40_74.csv'); L=L[L.ch.str[0]=='P'].groupby('ch').k_12B.mean(); PT=np.array([118,140,157,135.]); WT=np.array([28,37,39,40.]); out=[]
for a in range(4):
    A='ABCD'[a]; x=R[(R.arm==a)&(R.lab=='on')&(R.t>25)&(R.p>1.05*PT[a])]; y=R[(R.arm==a)&(R.lab=='off')&(R.t>25)]; o=O[(O.a==a)&(O.p>1.05*PT[a])&(O.w>WT[a])]; no=len(o)*fo; lo=(o.l>0).sum()*fo; n=len(x)-no; h=x.hit.sum()-lo; k=L[f'P{A}1']/2+L[f'P{A}2']/2; s=S[(S.A==a)&(S[['g0','g1','g2','g3']].max(axis=1)>.33)&(S[['pL','pR']].max(axis=1)>1.05*PT[a]/k)]
    for lab,lohi in(('all',(0,99)),('P<4.5 MeV',(0,4.5)),('P>4.5 MeV',(4.5,99))):
        m=(x.p/k>lohi[0])&(x.p/k<lohi[1]); mo=(o.p/k>lohi[0])&(o.p/k<lohi[1]); ss=s[(s[['pL','pR']].max(axis=1)>lohi[0])&(s[['pL','pR']].max(axis=1)<lohi[1])]; N=m.sum()-mo.sum()*fo; H=(x.hit&m).sum()-((o.l>0)&mo).sum()*fo
        out.append(dict(arm=A,sel=lab,N12B=round(N),P_liq=100*H/N,err=100*np.sqrt((x.hit&m).sum()+1)/N,acc=100*y.hit.mean(),sim_any=100*(ss.l>.1).mean(),sim_2MeV=100*(ss.l>2.).mean(),sim_3MeV=100*(ss.l>3).mean(),sim_4MeV=100*(ss.l>4).mean(),cosmic_P_liq=100*((o.l>0)&mo).sum()/max(mo.sum(),1),cos_share_of_liq=((o.l>0)&mo).sum()*fo/max((x.hit&m).sum(),1)))
T=pd.DataFrame(out); T.to_csv('liq_summary.csv',index=False); print(T.round(2).to_string())
# pulse shape: coincident electrons against free pulses, same amplitude
F=pd.read_parquet('liq_free.parquet'); 
for a in range(4):
    c=R[(R.arm==a)&(R.lab=='on')&R.hit&(R.t>12)&R.am.between(20,60)]; f=F[(F.arm==a)&(F.t>12)&F.amp.between(20,60)]; e=F[(F.arm==a)&(F.t<12)&F.amp.between(20,60)]; from scipy.stats import ks_2samp
    print('ABCD'[a],'area/amp coinc',np.percentile(c.ar/c.am,[16,50,84]).round(2),len(c),'free late',np.percentile(f.area/f.amp,[16,50,84]).round(2),'free 5-12 ms',np.percentile(e.area/e.amp,[16,50,84]).round(2),'KS free-coinc %.3f'%ks_2samp(c.ar/c.am,f.area/f.amp)[0],'afast/area',np.round([(c.af/c.ar).median(),(f.afast/f.area).median()],2))
