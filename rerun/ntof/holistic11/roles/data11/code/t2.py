"""t2.py -- hard counts per 7e12 p after the gain correction (hydrogen edge), background taken out; par, ded -> psa_<target>.npz and table. modes: nog (no gain), mul (E/g), add (E - 2.0 (g-1) MeV)"""
from common import *
S=np.load('gains.npz')
def counts(D,tg,mode,c,bars=range(8),lo=3.,hi=7.):
    N=np.zeros((8,27)); Q=0; nb=0; G=S['g_'+tg]
    for r,d in D.items():
        L=d['L']; k=np.digitize(d['t'],TB)-1; m=(k>=0)&(k<27)&(d['c'][L['b']]==c); g=G[c,L['bar'][m],k[m]]; E=d['E'][m]; E=E if mode=='nog' else E/g if mode=='mul' else E-2.*(g-1); h=(E>lo)&(E<hi); np.add.at(N,(L['bar'][m][h],k[m][h]),1); q=(d['c']==c)&(d['Q']>0); Q+=d['Q'][q].sum()/7e12; nb+=q.sum()
    return N,Q,nb
if __name__=='__main__':
    for tg in RUNS:
        D=load(tg); O={}; T=pd.DataFrame(index=TB[:-1].round(0))
        for md in('nog','mul','add'):
            x=[]
            for c in(0,1): N,Q,nb=counts(D,tg,md,c); b=bg(tg,TB,nb,Q); O[f'N_{md}_{c}']=N; O[f'Q_{c}']=Q; O[f'b_{c}']=b; x.append(N.sum(0)/Q-b); 
            T[md+' par'],T[md+' ded']=x; T[md+' d/p']=x[1]/x[0]
        T['err']=(1/O['N_mul_0'].sum(0)+1/O['N_mul_1'].sum(0))**.5; O['int_0'],O['int_1']=[np.mean(np.concatenate([d['Q'][(d['c']==c)&(d['Q']>0)] for d in D.values()]))/7e12 for c in(0,1)]; np.savez(f'psa_{tg}.npz',**O); print(tg,list(D),'Q',O['Q_0'],O['Q_1'],'mean intensity',O['int_0'],O['int_1']); print(T.round(3).to_string())
