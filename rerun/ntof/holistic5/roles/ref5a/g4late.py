import os
exec(open('/media/ucla/work/ntof_pass2/holistic5/slow/wfit.py').read().split("if __name__")[0]); os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a')
x=X['3He']; dl=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3; TT=np.array([17,20,25,30,40,52,79.4])
for n,lo,hi in(('low',1,2.5),('soft',1,1.75),('step',1.75,2.5),('hard',3,7)):
    for s,c in(('dir',dl<=1),('wand',dl>1)):
        O=np.zeros((2,6))
        for b in BARS:
            q=np.flatnonzero(c&(x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)&(x['ms']>17)); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],0*1.+(x['kind'][q]!=3)); r=np.random.default_rng(1)
            for _ in range(10): v=smear(e,r.normal(size=len(e)),*RP.ab(b)); k=(v>lo)&(v<hi); O[0]+=np.histogram(x['ms'][q][k],TT,weights=w[k])[0]/10; O[1]+=np.histogram(x['ms'][q][k],TT,weights=w[k]**2)[0]/10
        print(n,s,O[0].round(2),'+-',np.sqrt(O[1]).round(2))
y=X['E_3He']; print('edge low',np.histogram(y['ms'],TT,weights=y['w']*((y['p']>1)&(y['p']<2.5)).sum(1))[0].round(2), 'edge kinds',np.unique(y['kind'],return_counts=True)); k=x['kind']==3; print('12B etc in G4 list (kind 3), pulses >1 MeV per 7e12, 20-79 ms',x['w'][k&(x['ms']>20)&(x['p'].max(1)>1)].sum())
