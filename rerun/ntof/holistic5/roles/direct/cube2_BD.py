"""cube2.py -- Geant4 (decays removed) in [hydrogen/other][value/var][direct/wandered][time][energy .25 MeV, 1-9], 8 bars summed, Kapton factors applied; edge the same. Data from moder/cube.npz with the 12B and level correction of ref5a. -> cube2_BD.npz"""
exec(open('fit1.py').read().split("def model(")[0]); EB=Z['EB'][:33]; nE=32; O={}; IB=[i for i,b in enumerate(BARS) if b[0] in 'BD']
def spec(x,cut=1.,nrep=8,split_=True):
    r=np.random.default_rng(5); tof=72.2985*19.5/np.sqrt(x['E0'])*1e-3; dl=x['ms']-tof; ms=x['ms']+tof*(19.66/19.5-1); o=np.zeros((2,2,2,len(T)-1,nE)); hyd=(x['Z']==1)&(x['kind']!=2)
    for i,b in enumerate(BARS):
        if i not in IB: continue
        q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)&(ms>T[0])&(ms<T[-1])); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(nrep):
            s=smear(e,r.normal(size=len(e)),*RP.ab(b))
            for h in(1,0):
                for c in(0,1): m=(hyd[q]==bool(h))&((dl[q]>cut)==bool(c)); o[1-h,0,c]+=np.histogram2d(ms[q][m],s[m],[T,EB],weights=w[m])[0]/nrep; o[1-h,1,c]+=np.histogram2d(ms[q][m],s[m],[T,EB],weights=w[m]**2)[0]/nrep
    return o
for p in PERS:
    o=spec(Xc[p]); k=np.array([K[p],KN[p]]); o[:,0]*=k[:,None,None,None]; o[:,1]*=(k**2)[:,None,None,None]; O['G_'+p]=o
    d,v=[Z[f'{a}_{p}_0'][IB][...,:32].sum(0) for a in 'DV']; dp,dm=[Z[f'D_{p}_{s}'][IB][...,:32].sum(0) for s in 'pm']
    # 12B level correction: distribute the window corrections over the bins with the late spectrum, i.e. use the bin-by-bin late spectrum
    l=np.array([sum(np.diff(np.interp(mm(np.array([a,c],float),b,'prod'),ZP['AE'],np.r_[0,np.cumsum(ZP['H_'+b][u:v_].sum(0))]))[0]/float(ZP['Q_'+b[0]]) for b in np.array(BARS)[IB]) for a,c in zip(EB[:-1],EB[1:])])
    ee=np.array([ex(x,y) for x,y in zip(T[:-1],T[1:])]); f12=np.where(EB[:-1]<2.5,(29.14*2.80*len(IB)/8)/l[:6].sum(),(29.14*3.71*len(IB)/8)/l[8:24].sum())
    lv=np.where(EB[:-1]<2.5,.24*len(IB)/8*l/l[:6].sum(),.05*len(IB)/8*l/l[8:24].sum()); c=F[p]*np.outer(ee,l)/ex(ZP['TE'][u],ZP['TE'][v_])-F[p]*np.outer(ee,l*f12)-np.outer(np.diff(T),lv)
    O['D_'+p],O['V_'+p],O['S_'+p]=d+c,v,(dp-dm)/.04
for s in('E_none','E_3He','E_nopb'): O[s]=spec(Xc[s]).sum((0,2))
np.savez('cube2_BD.npz',T=T,EB=EB,mon=mon,**O)
for p in PERS: print(p,'data low/hard',O['D_'+p][:,:6].sum().round(),O['D_'+p][:,8:24].sum().round(),'G4 H dir/wand',O['G_'+p][0,0].sum((1,2)).round(),'other low',O['G_'+p][1,0][...,:6].sum((1,2)).round(),'hard',O['G_'+p][1,0][...,8:24].sum((1,2)).round())
