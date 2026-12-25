import pandas as pd,numpy as np
from lever_sim import load,rob
s68=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2
R=np.random.default_rng(0); err=lambda x:np.std([s68(R.choice(x,min(len(x),20000)))*1 for _ in range(30)])*np.sqrt(min(len(x),20000)/len(x))
import os; SM=float(os.environ["SM"]); ED=[2.9,3.3,3.7,4.2,4.8,5.5,6.5,8,11]
M=pd.read_parquet('trkscint.parquet'); M=M[(M.tanx.abs()<.45)&(M.tany.abs()<.45)&(M.x_local.abs()<170)&(M.y_local.abs()<170)]
out=[]
def tab(d,name,pos,tan,e,fitmask):
    k,_=rob(d[pos][fitmask].to_numpy(float),d[tan][fitmask].to_numpy(float)); r=(d[tan]-(k[0]+k[1]*d[pos])).to_numpy(float); return k,r
def bins(r,E,name,view):
    for lo,hi in zip(ED[:-1],ED[1:]):
        x=r[(E>=lo)&(E<hi)]
        if len(x)>200: out.append(dict(s=name,view=view,E=(lo+hi)/2,n=len(x),s68=s68(x),e=err(x),tail=np.mean(abs(x)>.25)))
for arm in 'AC':
    for t,(a,b) in {'12B':(25e6,80e6),'cap':(12e6,16e6)}.items():
        d=M[(M.arm==arm)&M.t_since_flash_ns.between(a,b)].copy()
        # per-run centring of the angle offset is not needed: the pass-2 map is applied; alpha per run checked below
        for v,p,q in (('h','x_local','tanx'),('v','y_local','tany')):
            k,r=tab(d,'',p,q,'Epl',np.ones(len(d),bool)); print(arm,t,v,'fit',k.round(5),'b*D(239.6)',round(k[1]*239.6,3),'n',len(d)); d['r'+v]=r; bins(r,d.Epl.to_numpy(),f'data {arm} {t}',v)
        if t=='12B': g=d.groupby('run').agg(n=('rh','size'),med=('rh','median'),s=('rh',s68)); print(arm,'per run s68 h: ',g[g.n>2000].s.describe()[['min','50%','max']].round(4).to_dict(),'offset',g[g.n>2000].med.abs().max().round(4))
S=[('sim 12B','g4_b12_gap.parquet',lambda d:d.op.isin(['Radioactivation'])),('sim cap','g4_lib_gap.parquet',lambda d:d.op.isin(['compt','conv','phot']))]
for n,f,sel in S:
    d=load(f); d=d[sel(d)&(d.th.abs()<.45)&(d.tv.abs()<.45)&(d.h.abs()<170)&(d.v.abs()<170)].copy()
    d['Et']=d.plas_bar_eV/1e6; d=d[(d.wall_bar_eV>.285e6)&(d.Et>2)]; d['E']=d.Et*(1+R.normal(0,1,len(d))*.17/np.sqrt(d.Et/3.4)); d=d[d.E>2.9]
    for v,p,q in (('h','h','th'),('v','v','tv')):
        r=np.zeros(len(d))
        d[q]=d[q]+R.normal(0,SM,len(d))
        for a in range(4):
            m=(d.arm==a).to_numpy(); k,_=rob(d[p].to_numpy()[m],d[q].to_numpy()[m]); r[m]=d[q].to_numpy()[m]-(k[0]+k[1]*d[p].to_numpy()[m]); 
            if a>1: print(n,a,v,k.round(5),round(k[1]*239.6,3))
        bins(r,d.E.to_numpy(),n,v)
        d['r'+v]=r
    d[['arm','ke0','E','rh','rv','op','ov']].to_parquet(f'lever_{n.replace(" ","_")}.parquet')
O=pd.DataFrame(out); O.to_csv('lever_cmp.csv',index=False); print(O.pivot_table(index='E',columns=['view','s'],values='s68').round(4).to_string()); print(O.pivot_table(index='E',columns=['view','s'],values='tail').round(4).to_string()); print(O.groupby('s').e.max())
