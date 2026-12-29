"""budget.py -- what each factor carries of data - Geant4 (corrected room, 3.6-20 and 1-20 ms), low and hard, from fit3b M2 (H on direct + wandered) and M2 'direct only'. -> budget.csv"""
from fit3b import *
R=[]
for edge in('lead','E_nopb'):
  for src in('Fe','Cu','Cl','mix'):
    for do in(False,True):
        for qn,q in(('3.6-20',slice(3,9)),('1-20',slice(0,9))):
            nm,x,e_,ch,n,O=joint('M2',edge,src,q=q,dironly=do,Lfree=(edge=='E_nopb')); f=mon[:,None]; t=None if src=='mix' else SR[src]/SR[src][8:24].sum()
            for i,p in enumerate(PER):
                G=Z['G_'+p][:,0]; E=Z[edge if edge=='E_nopb' else('E_3He' if p=='3He' else 'E_none')][0]; D=Z['D_'+p]; Pp,W_,H,L=x[i],x[3],x[4],x[7]
                hd,hw,nd,nw=G[0,0]*f,G[0,1]*f,G[1,0]*f,G[1,1]*f; ext=lambda n_:(H-1)*(n_ if src=='mix' else np.outer(n_[:,8:24].sum(1),t))
                g0=(G.sum((0,1))+E); parts=dict(beam_shape=G.sum((0,1))*(f-1),more_direct_neutrons=(Pp-1)*(hd+nd),photons=ext(Pp*nd+(0 if do else W_*nw)),fewer_wandered=(W_-1)*(hw+nw),edge_size=(L-1)*E)
                for w,s in(('low',slice(0,6)),('hard',slice(8,24))):
                    S=lambda a:a[q][:,s].sum(); R.append(dict(edge=edge,src=src,H_on='direct' if do else 'all',bins=qn,win=w,per=p,data=S(D),G4=S(g0),lack=S(D-g0),**{k:S(v) for k,v in parts.items()},rest=S(D-g0-sum(parts.values())),chi2=ch))
R=pd.DataFrame(R); R.to_csv('budget.csv',index=False); pd.set_option('display.width',250); print(R[(R.src.isin(['Fe','Cl']))&(R.bins=='1-20')].round(0).to_string())
g=R[R.bins=='1-20'].groupby(['edge','win','per'],sort=False)[['data','G4','lack','beam_shape','more_direct_neutrons','photons','fewer_wandered','edge_size','rest']]; print('mean over 8 forms'); print(g.mean().round(0)); print('min'); print(g.min().round(0)); print('max'); print(g.max().round(0))
