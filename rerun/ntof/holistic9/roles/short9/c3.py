"""c3.py -- two short parts together, per-run constants"""
from lib import *
z=np.load('pul.npz'); P=z['P']; win=P[:,0].astype(int); E=P[:,2]; bar=P[:,4]; N=len(run); Q=lambda m:np.bincount(win[m],minlength=N).astype(float)[OK]
G=run[OK]; L0=[HL['Li'],HL['Al'],HL['m18'],HL['Mn']]
for lab,y in(('walls .3-2',Q((E>.3)&(E<2))),('walls .3-.7',Q((E>.3)&(E<.7))),('walls .7-2',Q((E>.7)&(E<2)))):
    print(lab)
    for s in((),(6.35,),(8.4,),(7.13,),(11.07,),(14.1,),(6.35,19.3),(6.35,24.6),(6.35,14.1),(4.15,14.1),(4.15,24.6),(6.35,60)):
        X=np.stack([idx(h) for h in list(s)+L0],1)[OK]; p,e,d,_=fit(y,X,G,10); 
        if not s: d0=d
        k=len(s); print('  ',s,'gain %.1f'%(d0-d),p[:k].round(0),'+-',e[:k].round(0),'28Al %.0f 18m %.0f'%(p[k+1],p[k+2]))
