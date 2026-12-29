"""limit.py -- topology of the missing hard pulses against chlorine on the bars / walls: bar-bar shares of the missing part, share of chlorine allowed; soft pulses missing -> limit.csv"""
import pandas as pd,numpy as np; q=pd.read_csv('coint.csv'); q=q[(q.src=='data')&(q.cl=='hard')]; M=pd.read_csv('missing.csv'); tp=pd.read_csv('topo.csv').set_index('src'); R=[]
D='../../holistic3/room/'
def f(p,a,b): m=M[(M.per==p)&(M.t0>=a-.01)&(M.t1<=b+.01)]; return m.missing.sum()/m.data.sum(),np.sqrt((m.e_g4**2).sum()+(m.e_data.sum()*.7)**2)/m.data.sum()
for p in('none','B4C','3He'):
    for g in('same','other'):
        s=q[(q.per==p)&(q.g==g)].sort_values('t0'); e=s[s.t0<6]; w=e.n/e.n.sum(); de=(e.share*w).sum(); ee=np.sqrt((e.err**2*w**2).sum()); l=s[s.t0==11.]; dl,el=float(l.share.iloc[0]),float(l.err.iloc[0]); x,ex=f(p,1.01,7.); 
        # ordinary captures = data at 11-20 ms, allowance 15 % for a change of the mixture
        o=dl; eo=np.hypot(el,.15*dl); m=(de-(1-x)*o)/x; em=np.sqrt(ee**2+((1-x)*eo)**2+((o-de)/x*ex)**2)/x; r=dict(per=p,g=g,early=de,late=dl,missing_fraction=x,missing_share=m,err=em)
        for c in('c_bar','c_wall'): r[c]=tp.loc[c,g]; r['x_'+c]=(m-o)/(tp.loc[c,g]-o); r['ex_'+c]=np.hypot(em,eo)/(tp.loc[c,g]-o)
        R.append(r)
R=pd.DataFrame(R); R.to_csv('limit.csv',index=False); print(R.round(4).to_string())
d=pd.read_csv(D+'base_data.csv').groupby('per')[['soft','hard']].sum(); m=pd.read_csv(D+'base_mc.csv').groupby('set')[['soft','hard','v_soft','v_hard']].sum(); print(d.round(0)); print(m.round(0))
for p in('none','B4C','3He'): e='edge 3He lead' if p=='3He' else 'edge none lead'; S=[d.loc[p,k]-m.loc[p,k]-m.loc[e,k] for k in('soft','hard')]; print(p,'missing soft %.0f (+- %.0f for 5 %% of the hydrogen) hard %.0f'%(S[0],.05*m.loc[p,'soft'],S[1]))
