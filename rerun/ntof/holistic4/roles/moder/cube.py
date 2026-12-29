"""cube.py -- early plastic spectra 1-10 MeV in [bar, time, energy], 1.008-19.95 ms, per 7e12 p. Data with the tube law (role response) and with the old curve, gain +-2 %; Geant4 split into hydrogen / other captures / n,x, by region. -> cube.npz"""
import os,sys; OUT='/media/ucla/work/ntof_pass2/holistic4/moder/'; os.chdir('../response'); src=open('early2.py').read(); src=src[:src.index('MS={n:')].replace("H=os.getcwd()+'/'","H='/media/ucla/work/ntof_pass2/holistic4/response/'"); exec(src)
el=open('../photons/elspec.py').read(); i=el.index('def dspec'); j=el.index('def mspec'); EB=np.arange(1,10.01,.25); nE=len(EB)-1; exec(el[i:j]); D=dict(T=T,EB=EB)
def hist(e,ms,w,arm,bar,ab,nrep=6):
    r=np.random.default_rng(2); O=np.zeros((2,8,len(T)-1,nE))
    for i,b in enumerate(BARS):
        q=np.flatnonzero((arm=='DBAC'.index(b[0]))&(bar==int(b[1])-1)&(e>1e-3)&(ms>T[0])&(ms<T[-1]))
        for _ in range(nrep):
            s=smear(e[q],r.normal(size=len(q)),*ab(b)); O[0,i]+=np.histogram2d(ms[q],s,[T,EB],weights=w[q])[0]/nrep; O[1,i]+=np.histogram2d(ms[q],s,[T,EB],weights=w[q]**2)[0]/nrep
    return O
old=lambda b:(P.a[b],P.b[b])
for per,s in(('none','npn'),('B4C','b4n'),('3He','nph')):
    for nm,m in(('0',mnew()),('p',mnew(1.02)),('m',mnew(.98)),('old',mold)): D[f'D_{per}_{nm}'],D[f'V_{per}_{nm}']=dspec(per,m,T)
    x=dict(np.load(H3+f'ref3/room2/full_{s}.npz',allow_pickle=True)); h=(x['kind']==1)&(x['Z']==1); ms=x['t']/1e6
    f=lambda k,ab=RP.ab:hist(x['e'][k],ms[k],x['w'][k],x['arm'][k],x['bar'][k],ab)
    D[f'H_{per}']=f(h); D[f'N_{per}']=f(~h); D[f'Ho_{per}']=f(h,old); D[f'No_{per}']=f(~h,old)
    print(per,'G4 hard',D[f'N_{per}'][0][...,8:24].sum().round(1),'H step',D[f'H_{per}'][0][...,3:6].sum().round(1),'data hard',D[f'D_{per}_0'][...,8:24].sum().round(1),flush=True)
for k in('E_none','E_3He','E_nopb'):
    x=X[k]; w=x['w'][:,None]*np.ones((1,2)); e=x['p']; g=np.where((x['kind']==1)[:,None],LU[x['Z'][:,None],np.minimum((e*2).astype(int),23)],1.); n=len(e)
    a=[np.r_[q,q] for q in(x['ms'],x['arm'])]; D[k]=hist(np.r_[e[:,0],e[:,1]],a[0],np.r_[(w*g)[:,0],(w*g)[:,1]],a[1],np.r_[np.zeros(n,int),np.ones(n,int)],RP.ab)
    D[k+'o']=hist(np.r_[e[:,0],e[:,1]],a[0],np.r_[(w*g)[:,0],(w*g)[:,1]],a[1],np.r_[np.zeros(n,int),np.ones(n,int)],old)
    print(k,D[k][0][...,8:24].sum())
np.savez(OUT+'cube.npz',**D)
