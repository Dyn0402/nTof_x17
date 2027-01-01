"""look.py -- anatomy of the partners: early, late (26-79 ms) of run 224570 and cosmics"""
from lib10 import *; import sys; r=224570; z=np.load(f'run/x_{r}.npz'); t,ct,Et,i,x,cp,Ep,k=[z[a] for a in('t','ct','Et','i','x','cp','Ep','k')]; d=load(r); C=d['C'].astype(int); T=np.flatnonzero((C<8)&(d['E']>3)&(d['E']<7)); assert len(T)==len(t)
# own wall within 30 ns of the tag
own=np.zeros(len(T),bool)
for a in range(4):
    q=np.flatnonzero((C>=8)&((C-8)//4==a)&(d['E']>.15)); m=np.flatnonzero(ct//2==a); lo=np.searchsorted(d['K'][q],d['K'][T[m]]-40); hi=np.searchsorted(d['K'][q],d['K'][T[m]]+40); own[m]=hi>lo
np.save(f'run/own_{r}.npy',own)
on=np.abs(x)<W; of=(np.abs(x)>70)&(np.abs(x)<310); EP=[.3,.5,.8,1.2,2,3,5,8,12,40]
for nm,lo,hi in(('early 3-11',3,11),('late 26-79',26,79)):
    w=(t>=lo)&(t<hi); print('==',nm,'tags',w.sum(),'own wall %.3f'%own[w].mean()); q=w[i]
    print(' dt P',np.histogram(x[q&(k<2)],np.arange(-30,31,3))[0]); print(' dt W',np.histogram(x[q&(k>1)],np.arange(-30,31,3))[0])
    for z_ in range(4): a=np.histogram(Ep[q&on&(k==z_)],EP)[0]-F*np.histogram(Ep[q&of&(k==z_)],EP)[0]; print(' ',KN[z_],'partner energy',EP,(a/max(a.sum(),1)).round(2))
    for o in(0,1):
        v=w&(own==bool(o)); y=[(v[i]&on&(k==z_)).sum()-F*(v[i]&of&(k==z_)).sum() for z_ in range(4)]; print('  own wall',o,'tags',v.sum(),'shares',np.round(100*np.array(y)/v.sum(),2),'all %.2f'%(100*sum(y)/v.sum()))
    for l,h in((3,4),(4,5),(5,7)): v=w&(Et>=l)&(Et<h); y=[(v[i]&on&(k==z_)).sum()-F*(v[i]&of&(k==z_)).sum() for z_ in range(4)]; print('  tag',l,h,'n',v.sum(),np.round(100*np.array(y)/v.sum(),2),'all %.2f'%(100*sum(y)/v.sum()))
    M=np.zeros((8,24)); n=np.bincount(ct[w],minlength=8); np.add.at(M,(ct[i[q&on]],cp[q&on]),1); A=np.zeros((8,24)); np.add.at(A,(ct[i[q&of]],cp[q&of]),F); print('  tags per bar',n); print('  share %% per tag bar (row) and partner channel'); print('      ',' '.join('%5s'%c for c in CH)); 
    for a in range(8): print('  ',CH[a],' '.join('%5.2f'%v for v in 100*(M-A)[a]/n[a]))
