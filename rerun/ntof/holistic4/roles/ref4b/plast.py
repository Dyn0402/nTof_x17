"""plast.py -- claims 4 and 5: 12B part of the plastic counts and its weight; ratio with and without lead; amplitude spectra of early and production runs in mV"""
import sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); os.chdir('/media/ucla/work/ntof_pass2/holistic4/hard')
from lib import *; np.set_printoptions(linewidth=210,precision=2,suppress=True)
T=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,19.95]); H=lambda s:(lambda b:[np.histogram(b[(b[:,0]>lo)&(b[:,0]<hi),1],T,weights=b[(b[:,0]>lo)&(b[:,0]<hi),2])[0] for lo,hi in((3,7),(1,1.75),(1.8,2.4))])(bars(loadmc(s)))
G={s:H(s) for s in('none','B4C','3He','E_none','E_3He','E_nopb')}
for p in('none','B4C','3He'):
    for k,(lo,hi) in enumerate(((3,7),(1,1.75),(1.8,2.4))):
        d,v=cube(p,T,[lo,hi]); r,_=cube(p,T,[lo,hi],sub=False); d=d.sum((0,2)); r=r.sum((0,2)); b=r-d; e=G['E_3He' if p=='3He' else 'E_none'][k]; g=G[p][k]; n=G['E_nopb'][k]
        print(p,(lo,hi),'raw',r,'sum',r.sum().round(0)); print('   12B part',b,b.sum().round(1)); print('   ratio lead  ',d/(g+e),'sum %.2f missing %.0f'%(d.sum()/(g+e).sum(),(d-g-e).sum())); print('   ratio nolead',d/(g+n),'sum %.2f missing %.0f'%(d.sum()/(g+n).sum(),(d-g-n).sum())); print('   ratio no edge',d/g,'sum %.2f missing %.0f'%(d.sum()/g.sum(),(d-g).sum())); print('   12B x1.2',(d-.2*b)/(g+e),'x.8',(d+.2*b)/(g+e))
print('gains'); print(GN.unstack().round(3)); z=np.load(H3+'ref3/room2/r_224457.npz'); print('AE',z['AE'][:3],z['AE'][-3:],z['TE'][:3],z['TE'][-3:],z['H_A1'].shape)
for r,p in((224345,'none'),(224450,'B4C'),(224457,'3He'),(224570,'prod')):
    z=np.load(H3+f'ref3/room2/r_{r}.npz'); a=z['AE']; TE=z['TE']; print(r)
    for lab,(x,y) in(('1-11',(1.0,11.)),('32-79',(32.,79.))):
        u,w=np.searchsorted(TE,[x,y])
        for b in BARS:
            h=z['H_'+b][u:w].sum(0); mE=mv(np.array([3.,5.,7.,8.,9.]),GN[p,b]*P.k[b],P.c[b]*GN[p,b]); B=np.r_[50,75,100,150,200,250,300,350,400,500,600,800,1000,1500,2000,4000]; print('  ',lab,b,'mV at 3 5 7 8 9 MeV',mE.round(0),np.diff(np.interp(B,a,np.r_[0,np.cumsum(h)])).round(0).astype(int))
