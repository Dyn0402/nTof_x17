"""regfit.py -- can one region of Geant4, scaled, supply the missing pulses? 18 numbers: counts of 3-8 MeV without and with a wall pulse, 3 time slices, 3 targets, six bars. Templates: captures per region (non-H), beam-edge source with free factor 0-2.5. Data error 5 % + counts. -> regfit.csv"""
from lib import *; from scipy.optimize import lsq_linear; import itertools
REG=['target','chamber','wall','plastic','liquid','frame','floor','hall']; TB=[(1.0079,4),(4,7),(7,19.95)]; D=H3+'room/'; six=['A1','A2','B2','C1','C2','D1']; ok={('DBAC'.index(b[0]),int(b[1])-1) for b in six}
y=[];ey=[];ed=[];eed=[];tpl=[];vt=[]
PS=dict(none='npn',B4C='b4n',**{'3He':'nph'})
for per in PS:
    x=dict(np.load(H3+f'ref3/room2/full_{PS[per]}.npz',allow_pickle=True)); t=x['t']/1e6; sx=np.array([(a,b) in ok for a,b in zip(x['arm'],x['bar'])]); g=x['gm']>.31
    cab=np.array(['cable' in str(n).lower() for n in x['names']])[x['nm']]
    for a,b in TB:
        d=pd.read_csv(D+f'base_data_t{a:g}-{b:g}.csv'); d=d[(d.per==per)&d.bar.isin(six)].sum(numeric_only=True); m=pd.read_csv(D+f'base_mc_t{a:g}-{b:g}.csv'); m=m[(m.set==('edge 3He lead' if per=='3He' else 'edge none lead'))&m.bar.isin(six)].sum(numeric_only=True)
        for w in(0,1):
            y.append(d.p3 if w else d.s3-d.p3); ey.append(np.hypot(.05*y[-1],(d.v_p3 if w else d.v_s3)**.5)); ed.append(m.p3 if w else m.s3-m.p3); eed.append((m.v_p3 if w else m.v_s3)**.5)
            q=sx&(x['e']>3)&(x['e']<8)&(t>a)&(t<b)&(g==bool(w)); tpl.append([x['w'][q&(x['reg']==r)].sum() for r in range(8)]); vt.append([(x['w'][q&(x['reg']==r)]**2).sum() for r in range(8)])
y,ey,ed,eed=map(np.array,(y,ey,ed,eed)); Tm=np.array(tpl); V=np.array(vt); print('G4 sum',Tm.sum(0).round(1)); np.savez('regfit.npz',y=y,ey=ey,ed=ed,eed=eed,Tm=Tm,V=V)
def fit(rs,extra=None,edge=True):
    base=Tm.sum(1); f=np.ones(8)
    for it in range(4):
        e=np.sqrt(ey**2+(V*f**2).sum(1)+eed**2); A=[Tm[:,r] for r in rs]; up=[60.]*len(rs)
        if extra is not None: A.append(extra); up.append(np.inf)
        A.append(ed); up.append(1.5); A=np.array(A).T; r=lsq_linear(np.vstack([A/e[:,None],np.r_[np.zeros(A.shape[1]-1),1/.5]]),np.r_[(y-base-ed)/e,0],bounds=([-0.]*(A.shape[1]-1)+[-1.],up)); f=np.ones(8); f[list(rs)]+=r.x[:len(rs)]
    return 2*r.cost,r.x
if __name__=='__main__':
    R=[]; c,x=fit(()); print('G4 + edge only: chi2 %.0f / 17'%c, x)
    for n in(1,2):
        for rs in itertools.combinations(range(8),n):
            c,x=fit(rs); R.append(dict(scaled='+'.join(REG[r] for r in rs),chi2=c,factors=' '.join('%.1f'%(1+v) for v in x[:-1]),edge=1+x[-1]))
    c,x=fit(tuple([1,3,4,5,6,7,0])); R.append(dict(scaled='all free',chi2=c,factors=' '.join('%.1f'%(1+v) for v in x[:-1]),edge=1+x[-1]))
    A=Tm.sum(1); c,x=fit((),extra=A); R.append(dict(scaled='all regions, one factor',chi2=c,factors='%.2f'%(1+x[0]),edge=1+x[-1]))
    R=pd.DataFrame(R).sort_values('chi2'); R.to_csv('regfit.csv',index=False); print(R.round(2).head(30).to_string())
