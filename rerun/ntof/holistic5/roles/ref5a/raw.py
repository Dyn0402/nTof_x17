"""raw.py -- own look at the raw pulse lists p_<run>.npz (hard/getp.py: plastics > 8 mV, .8-20.3 ms): counts per 7e12 p in soft/step/hard by time, split by bunch intensity and by gap to the previous recorded bunch; separations; energies with the tube law of role response."""
import sys,numpy as np,pandas as pd
sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic4/response','/media/ucla/work/ntof_pass2/holistic2/escale']; import os; os.chdir('/media/ucla/work/ntof_pass2/holistic4/response'); import resp as RP; os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a')
B=['A1','A2','B1','B2','C1','C2','D1','D2']; T=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,17,20.]); W=dict(soft=(1,1.75),step=(1.75,2.5),hard=(3,7)); PR={224345:'none',224450:'pre',224457:'pre'}; R=[]; S=[]
for r in(224345,224450,224457):
    z=np.load(f'/media/ucla/work/ntof_pass2/holistic4/hard/p_{r}.npz'); P=z['P']; b=z['bunches']; P=P[P['liq']==0]; bn=b[:,0].astype(int); I=np.zeros(max(bn.max(),P['bunch'].max())+2); I[bn]=b[:,1]
    P=P[I[P['bunch']]>0]; ub,inv=np.unique(P['bunch'],return_inverse=True); o=np.argsort(inv,kind='stable'); st=np.searchsorted(inv[o],np.arange(len(ub)+1)); tf=np.array([np.median(P['tf'][o[i:j]]) for i,j in zip(st[:-1],st[1:])]); t=(P['tof']-tf[inv])/1e6
    bar=P['arm']*2+P['det']-1; hi=I[P['bunch']]>5.5e12; Q=[b[b[:,1]<=5.5e12,1].sum()/7e12,b[b[:,1]>5.5e12,1].sum()/7e12]; print(r,'tflash spread',np.percentile(tf,[1,50,99]).round(0),'Q par/ded',np.round(Q,1),flush=True)
    for i,bb in enumerate(B):
        m=bar==i; mv,tt,h,bu=P['mV'][m],t[m],hi[m],P['bunch'][m]; k=np.lexsort((tt,bu)); mv,tt,h,bu=mv[k],tt[k],h[k],bu[k]; dt=np.r_[1e9,np.where(np.diff(bu)==0,np.diff(tt)*1e6,1e9)]
        n=np.histogram(tt,T)[0]/sum(Q); S.append(dict(run=r,bar=bb,**{f'n{a:.0f}':x for a,x in zip(T,n)},**{f'rateMHz{a:.0f}':x/d/1e3 for a,x,d in zip(T,n,np.diff(T))}))
        for w,(a,c) in W.items():
            e=RP.mV(np.array([a,c],float),bb,PR[r]); q=(mv>=e[0])&(mv<e[1])
            for c_ in(0,1): y=np.histogram(tt[q&(h==c_)],T)[0]; R+=[dict(run=r,bar=bb,win=w,ded=c_,Q=Q[c_],t0=T[j],n=y[j]) for j in range(len(T)-1)]
        s=[np.histogram(dt[(tt>a)&(tt<c)],[0,50,100,150,200,300,500,1000])[0] for a,c in((1,1.6),(5,7),(14,20))]; S[-1]['sep']=str([x.tolist() for x in s])
R=pd.DataFrame(R); S=pd.DataFrame(S); R.to_csv('raw.csv',index=False); S.to_csv('rates.csv',index=False)
g=R.groupby(['run','win','t0','ded'])[['n']].sum().n.unstack(); q=R.groupby(['run','ded']).Q.first().unstack(); pd.set_option('display.width',220)
for w in W: print(w); print(pd.DataFrame({r:[f'{(g.loc[r,w].iloc[j].sum())/q.loc[r].sum():.1f}  d/p {g.loc[r,w].iloc[j][1]/q.loc[r,1]/(g.loc[r,w].iloc[j][0]/q.loc[r,0]):.3f}+-{np.sqrt(1/g.loc[r,w].iloc[j][1]+1/g.loc[r,w].iloc[j][0]):.3f}' for j in range(len(T)-1)] for r in PR},index=T[:-1]))
c=[x for x in S if x.startswith('rate')]; print(S.set_index(['run','bar'])[c].round(3).to_string()); print(S[['run','bar','sep']].to_string())
