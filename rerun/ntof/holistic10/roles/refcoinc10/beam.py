"""beam.py <run..> -- own partner shares in beam runs; late windows; cosmic part subtracted with cos.json (rate x live) -> beam_<run>.json"""
from lib10 import *; import sys,json; cj=json.load(open('cos.json')); rc=np.array(cj['part'])/cj['live']; rt=cj['tags']/cj['live']
for r in map(int,sys.argv[1:]):
    d=load(r); C=d['C'].astype(int); o,n=offs(d); oc=np.load('run/off_cos.npy'); o=np.where(np.isnan(o),0,o); nL=int(d['nL']); nE=nL*float(d['QE'])/float(d['QL']); T,i,j,dt=pairs(d); x=dt-o[C[T[i]],C[j]]; k=kind(C[T[i]],C[j]); on=np.abs(x)<W; of=(np.abs(x)>70)&(np.abs(x)<310); t=d['T'][T]; R={'run':r,'nE':nE,'nL':nL}; np.savez(f'run/x_{r}.npz',t=t,ct=C[T],Et=d['E'][T],i=i,x=x,cp=C[j],Ep=d['E'][j],k=k)
    print(r,'bunches early ~%.0f late %d QE %.0f QL %.0f'%(nE,nL,d['QE'],d['QL']))
    for a,b in((1.01,3),(3,6),(6,11),(11,20),(26,40),(40,52),(52,65),(65,79)):
        m=(t>=a)&(t<b); N=m.sum(); q=m[i]; y=np.array([(q&on&(k==z)).sum() for z in range(4)]); ac=F*np.array([(q&of&(k==z)).sum() for z in range(4)]); e=np.sqrt(y+ac*F); live=(nE if b<21 else nL)*(b-a)*1e-3; s=y-ac; cs=rc*live; Nc=rt*live; R[f'{a}-{b}']=dict(N=int(N),s=s.tolist(),e=e.tolist(),cos=cs.tolist(),Nc=Nc,acc=ac.tolist())
        print(f'  {a:5}-{b:<3} N {N:7d} cosmic tags {Nc:6.0f} |','  '.join('%s %.2f'%(KN[z],100*s[z]/max(N,1)) for z in range(4)),'| all %.2f+-%.2f  cosmic part %.2f -> without cosmics %.2f+-%.2f'%(100*s.sum()/N,100*(e**2).sum()**.5/N,100*cs.sum()/N,100*(s-cs).sum()/max(N-Nc,1),100*(e**2).sum()**.5/max(N-Nc,1)),'acc %.2f'%(100*ac.sum()/N))
    json.dump(R,open(f'beam_{r}.json','w'))
