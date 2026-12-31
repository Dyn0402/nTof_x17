"""c1.py -- own refit of the 28Al places: spectra (walls, bars) and height with own data fit and own smearing; nuisance: wall scale, bar scale, photon efficiency, wall/bar efficiency. Then limit on early hard pulses."""
import numpy as np,uproot,re,pandas as pd,itertools,sys
from scipy.optimize import minimize,nnls,least_squares
from h2 import *; from ntof_calorimetry import scint_cal as sc
eW=np.array([.2,.3,.4,.5,.6,.8,1,1.2,1.4,1.6,2,3,4]); eP=np.array([.5,.8,1,1.4,1.8,2.3,3,4.5,9]); X=np.stack([rate(h) for h in HL],1)[OK]
EB=w['EB']; bb=w['B'].sum(1); Bq=lambda a,b: bb[:,np.searchsorted(EB,a-1e-6):np.searchsorted(EB,b-1e-6)].sum(1).astype(float)[OK]
f=lambda ys:np.array([[r[0][1],r[1][1],r[0][2],r[1][2]] for r in (fit(y,X) for y in ys)])
DW=f([q((E>=a)&(E<b)) for a,b in zip(eW[:-1],eW[1:])]); DB=f([Bq(a,b) for a,b in zip(eP[:-1],eP[1:])]); H=np.load('h2.npz'); DY=H['all']
np.savez('c1_data.npz',W=DW,B=DB,Y=DY); print('28Al walls .5-1.2 %.0f, bars 1-3 %.0f'%(DW[3:7,2].sum(),DB[2:6,2].sum())); print('short: walls .3-2 %.0f'%DW[1:10,0].sum())
rng=np.random.default_rng(9)
def tm(fn,kw=1.,kb=1.,d='../short9/sim/'):
    n=int(re.search(r'Run Summary.*events (\d+)',open(d+fn+'.log').read()).group(1)); a=uproot.open(d+fn+'_clu.root')['clu'].arrays(['arm','g','p','wy'],library='np'); hw=hb=hy=0.; NR=6; r=np.random.default_rng(4)
    for _ in range(NR):
        for i,A in enumerate('DBAC'):
            m=a['arm']==i
            for b in(0,1):
                x=a['p'][m,b].astype(float); x=x[x>.1]; hb=hb+np.histogram(kb*sc.plastic_MeV(sc.smear_mV(x,f'{A}{b+1}',r,period='prod'),f'{A}{b+1}',period='prod')[0],eP)[0]
            for g in range(4):
                x=a['g'][m,g].astype(float); k=x>.05; e=kw*sc.smear_wall_mV(x[k],f'{A}{g+1}',r)/sc.W.k[f'{A}{g+1}']; hw=hw+np.histogram(e,eW)[0]; yy=a['wy'][m,g][k]+r.normal(size=k.sum())*50/np.sqrt(np.maximum(e,.3)); hy=hy+np.histogram(yy[(e>.4)&(e<2)],H['eY'])[0]
    h=np.r_[hw,hb,hy]/NR; return h/n,np.sqrt(np.maximum(h,.3))/n
gg=pd.read_csv('../short9/al28_vol.csv').set_index('name')
PL=dict(al_cap=['He3Cap_Al'],al_coil=['h3_coil'],al_plate=['SupportPlate_Al'],al_frame=['GasFrame_Al'],al_wfl=['WindowFlange_Al'],al_hold=[n for n in gg.index if 'hold_u' in n],al_post=[n for n in gg.index if 'Mech_post' in n],al_mpl=[n for n in gg.index if 'Mech_plate_in' in n]); K=list(PL)+['al_far']; rest=gg[~gg.index.isin(sum(PL.values(),[]))]
def build(kw,kb):
    T={k:tm(k,kw,kb) for k in K}; n=np.array([gg.loc[PL[k],'dec'].sum() if k!='al_far' else rest.b1.sum()/T0['al_far'][0][14:18].sum() for k in K]); return np.array([T[k][0]*m for k,m in zip(K,n)]).T,np.array([T[k][1]*m for k,m in zip(K,n)]).T,n
T0={'al_far':tm('al_far')}
y=np.r_[DW[:,2],DB[:,2],DY[:,2]]; e=np.r_[DW[:,3],DB[:,3],DY[:,3]]; iw,ib,iy=slice(0,12),slice(12,20),slice(20,29)
A0,V0,n0=build(1,1); D={'w':(build(1.05,1)[0]-A0)/.05,'b':(build(1,1.05)[0]-A0)/.05}
faces=[K.index(k) for k in('al_coil','al_plate','al_wfl','al_mpl')]
def grp(ix): j=[i for i in range(len(K)) if i not in ix]; return [ix,j]
def solve(G,sys_=.04,nw=.03,nb=.025,ne=0.,use='wby',lab='',free=False,pr=True):
    """G: list of groups of places, each one factor. nuisances: wall scale, bar scale, bar/wall efficiency ratio (ne, 0 = fixed)"""
    sel=np.r_[tuple(np.r_[s] for s,c in((iw,'w'),(ib,'b'),(iy,'y')) if c in use)]
    def model(p):
        x=p[:len(G)]; a=np.zeros(len(K)); [a.__setitem__(g,v) for g,v in zip(G,x)]; m=(A0+D['w']*p[-3]+D['b']*p[-2])@a; m=m.copy(); m[ib]*=1+p[-1]; return m,(V0**2)@(a**2)
    def res(p): m,v=model(p); return np.r_[((y-m)/np.sqrt(e**2+(sys_*y)**2+v))[sel],p[-3]/max(nw,1e-6),p[-2]/max(nb,1e-6),p[-1]/max(ne,1e-6)]
    r=least_squares(res,np.r_[np.ones(len(G)),0,0,0],bounds=(np.r_[np.zeros(len(G)),-.2,-.2,-.6],np.r_[np.full(len(G),20),.2,.2,1.5])); c=np.sqrt(np.diag(np.linalg.pinv(r.jac.T@r.jac))); m,v=model(r.x); s=(y-m)/np.sqrt(e**2+(sys_*y)**2+v)
    if pr: print(f'{lab:58s} factors',r.x[:len(G)].round(2),'+-',c[:len(G)].round(2),'| scales w %+.3f b %+.3f, bar/wall eff %+.2f'%tuple(r.x[-3:]),'| chi2 w %.0f b %.0f y %.0f total %.1f'%((s[iw]**2).sum(),(s[ib]**2).sum(),(s[iy]**2).sum(),2*r.cost))
    return r.x,2*r.cost
if __name__=='__main__':
    allp=[list(range(len(K)))]; two=grp(faces)
    for kwgs,l in((dict(nw=0,nb=0),'no nuisances'),(dict(),'scales 3 % and 2.5 %'),(dict(nw=.06,nb=.05),'scales 6 % and 5 %'),(dict(ne=.15),'scales, bar/wall efficiency 15 %'),(dict(ne=1.),'scales, bar/wall efficiency free'),(dict(sys_=0.),'scales, no 4 % per bin'),(dict(use='wb'),'scales, without height'),(dict(use='by'),'scales, without the wall spectrum'),(dict(use='wy',ne=0),'scales, walls only')):
        solve(allp,lab='one factor, '+l,**kwgs); solve(two,lab='two places, '+l,**kwgs)
    print('other groupings, scales + 15 % efficiency')
    for l,g in(('plates alone',['al_plate']),('window flange alone',['al_wfl']),('coil alone',['al_coil']),('faces + capsule',['al_coil','al_plate','al_wfl','al_mpl','al_cap']),('faces + hold',['al_coil','al_plate','al_wfl','al_mpl','al_hold']),('all near (no far)',[k for k in K if k!='al_far']),('all but posts and far',[k for k in K if k not in('al_far','al_post')])): solve(grp([K.index(k) for k in g]),ne=.15,lab=l)
    print('Geant4 parts, walls .5-1.2 / bars 1-3 / decays:',{k:(round(A0[iw][3:7,i].sum()),round(A0[ib][2:6,i].sum()),round(n0[i])) for i,k in enumerate(K)})
