"""hi2.py TARGET -- spectrum 3.4-9 MeV of each bar against its own at 2.4-7.5 ms: one scale g (multiplicative) or one shift d (MeV) ; compared with the hydrogen edge (at 2.0 MeV) of gains.npz."""
import sys; from common import *
tg=sys.argv[1]; D=load(tg); ED=np.arange(3.5,9.01,.5); GG=np.arange(.9,1.32,.01); SS=np.arange(-.3,.9,.03); S=np.load('gains.npz')['g_'+tg]; E=np.concatenate([d['E'] for d in D.values()]); t=np.concatenate([d['t'] for d in D.values()]); b=np.concatenate([d['L']['bar'] for d in D.values()]); c=np.concatenate([d['c'][d['L']['b']] for d in D.values()])
HG=np.zeros((2,8,27))+np.nan; HC=HG.copy()
for cl in(0,1):
    for k0,k1 in((0,2),(2,5),(5,8),(8,11),(11,14),(14,17),(17,19)):
        o=[]
        for i in range(8):
            s=(b==i)&(c==cl); R=np.histogram(E[s&(t>=TB[19])&(t<TB[23])],ED)[0].astype(float); e=E[s&(t>=TB[k0])&(t<TB[k1])]
            def q(f): r=[]; 
            y=[np.histogram(e/g,ED)[0] for g in GG]; z=[np.histogram(e-d,ED)[0] for d in SS]; X=lambda v:((v-v.sum()/R.sum()*R)**2/(v+(v.sum()/R.sum())**2*R+1)).sum(); u=np.array([X(v) for v in y]); w=np.array([X(v) for v in z]); o.append((GG[u.argmin()],u.min()/9,SS[w.argmin()],w.min()/9))
        o=np.array(o); HG[cl,:,k0:k1]=o[:,0][:,None]; HC[cl,:,k0:k1]=o[:,1][:,None]; m=S[cl,:,k0:k1].mean(1); print(tg,cl,'%5.0f-%5.0f'%(TB[k0],TB[k1]),'g',o[:,0].round(2),'mean %.3f'%o[:,0].mean(),'| edge',m.round(2),'mean %.3f'%m.mean(),'| chi2 %.1f'%o[:,1].mean(),'| shift mean %.2f MeV (edge %.2f) chi2 %.1f'%(o[:,2].mean(),2*(m.mean()-1),o[:,3].mean()),flush=True)

np.savez(f'hi2_{tg}.npz',g=HG,chi=HC)
