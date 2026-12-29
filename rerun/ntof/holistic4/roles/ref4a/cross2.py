"""cross2.py -- opposite arms with the matched DREAM triggers (match/flags3), own code: +-25 ns, late, runs >= 84, even / odd runs, high-energy probe; cosmics from beam-off trees taken from opp_data.csv scaled to the live time. -> cross2.csv"""
import glob,os,numpy as np,pandas as pd; from ntof_calorimetry import scint_cal as S
new=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/spec/resp_2_K.csv').set_index('bar'); g=np.linspace(0,60,12001); cv={b:(lambda p:np.where(g<p.L0,p.k*g,p.k*(p.L0+(g-p.L0)/(1+p.c*np.maximum(g-p.L0,0)))))(new.loc[b]) for b in new.index}
E={}; OP=[('A','C'),('C','A'),('B','D'),('D','B')]; O=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic/match/flags3/run_*.parquet')):
    r=int(os.path.basename(f).split('_')[1])
    if r<84: continue
    d=pd.read_parquet(f,columns=['t_ns']+[f'{k}_{a}' for a in 'ABCD' for k in('wmv','wg','wboth','pmv','pb','tp')]); d=d[(d.t_ns>2.5e7)&(d.t_ns<7.6e7)]; q={}
    for a in 'ABCD':
        pb=d['pb_'+a].to_numpy(); m=d['pmv_'+a].fillna(0).to_numpy(float); e=np.where(pb==0,np.interp(m,cv[a+'1'],g),np.where(pb==1,np.interp(m,cv[a+'2'],g),0))/S.LE; ph=np.where(pb==0,m/S.edge(a+'1'),np.where(pb==1,m/S.edge(a+'2'),0)); wg=d['wg_'+a].to_numpy(); ed=np.array([S.edge(f'W{a}{i}') for i in(1,2,3)]+[S.edge(f'W{a}4',r)]); w=np.where(wg>=0,d['wmv_'+a].fillna(0)/ed[wg.clip(0)],0)*d['wboth_'+a].to_numpy(); q[a]=(e,ph,w)
    for X,Y in OP:
        m=(q[X][1]>1)&(q[X][2]>1)&(q[Y][0]>=3)&(q[Y][0]<9); O.append(pd.DataFrame(dict(run=r,X=X,Y=Y,E=q[Y][0][m],h=q[Y][2][m]>1,t=d.t_ns.to_numpy()[m]/1e6)))
O=pd.concat(O); D=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/ref4a/opp_data.csv').set_index(['X','Y']); G=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/ref4a/opp.csv'); G=G[G.what=='opposite'].set_index('pair'); live=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/far/live.csv').live_s.sum(); s=live/(35355*.0785); R=[]
for nm,z in dict(all=O,even=O[O.run%2==0],odd=O[O.run%2==1],late45=O[O.t>45]).items():
    fr=dict(all=1.,even=(O.run%2==0).mean(),odd=(O.run%2==1).mean(),late45=.0) [nm]; fr=fr if nm!='late45' else 31/51.
    for X,Y in OP:
        y=z[(z.X==X)&(z.Y==Y)]; c=D.loc[(X,Y)]; cn,ch=c.cn/c.f*s*fr,c.ch/c.f*s*fr; n,h=len(y)-cn,y.h.sum()-ch; p=h/n; e=np.sqrt(max(p*(1-p),1e-3)*len(y))/n; gp=G.G4_inner[f'{X}>{Y}'];eg=G.e_G4[f'{X}>{Y}']; R.append(dict(sel=nm,pair=X+'>'+Y,n=len(y),cos=cn,P=p,G4=gp,r=p/gp,e=p/gp*np.hypot(e/p,eg/gp)))
R=pd.DataFrame(R); R.to_csv('/media/ucla/work/ntof_pass2/holistic4/ref4a/cross2.csv',index=False); print(R.round(3).to_string())
for nm,x in R.groupby('sel'): w=1/x.e**2; m=(w*x.r).sum()/w.sum(); c2=(w*(x.r-m)**2).sum(); print(nm,'%.3f +- %.3f chi2 %.1f/3 scaled +- %.3f'%(m,w.sum()**-.5,c2,w.sum()**-.5*max(1,(c2/3)**.5)))
