"""rate.py -- C3: observed (select, Runs 1, 2 and B) against the simulated X-rays folded with muon positions, fiducial area, efficiency(r) from injection, resolution.
Argon yield: window count minus a straight-line background from side bands; also raw. Donor points already passed the cuts once, so the loss of genuine points in the shape cuts is not in the efficiency (see cuts_test.py)."""
from refcommon import *; import sys; sys.path.insert(0,'../select'); rng=np.random.default_rng(7)
i=pd.read_parquet(W+'select/inj_scored.parquet'); b=np.r_[0,3,5,6.5,8,10,12.5,15,20,30,45,60,90,120]; c=(b[1:]+b[:-1])/2
def eff(lo,hi): q=i[i.E.between(lo,hi)]; return q.groupby(pd.cut(q.r,b),observed=False).hit.mean().to_numpy()
EF={'Ar':eff(.3,.65),'up':eff(.8,1.5)}
g=pd.concat([pd.read_parquet(W+f'geant/dep_main_s{k}.parquet') for k in(1,2)]); N=999990
g=g[(g.pdg==22)&(g.e>1.5)]; k0=.455/2.96
S0=np.sqrt(.14**2/2.96+.05**2)
P=.78
def fold(row,r0,win,src,scale=k0,ef=None,extra=0.):
    p=pd.read_parquet(W+f'select/pairs_{row}.parquet',columns=['is_mu','strip_x','strip_y']); p=p[p.is_mu]; s=p.iloc[rng.integers(0,len(p),len(g))]
    ok=(s.strip_x.to_numpy()+g.dxm/P).between(8,503).to_numpy()&(s.strip_y.to_numpy()+g.dym/P).between(32,474).to_numpy()
    e=g.e.to_numpy(); m=e*scale*(1+np.sqrt(.14**2/e+.05**2+extra**2)*rng.normal(size=len(g))); w=g.w.to_numpy()*ok*(g.r.to_numpy()>r0)
    ar=(g.ke.between(2.9,3.25)).to_numpy(); u=np.interp(g.r,c,EF[ef or src]); sel=(ar if src=='Ar' else ~ar if src=='notAr' else np.ones(len(g),bool))&(m>win[0])&(m<win[1])
    return (w*u*sel).sum()/N*1e5,(w*sel).sum()/N*1e5,(w*(ar if src=='Ar' else ~ar)).sum()/N*1e5
NM={'A1':28790,'A2':90483,'B':113966}
if __name__=='__main__':
    R=[]
    for r0 in(8,12,20):
        for row in NM:
            q=pd.read_parquet(W+f'select/cand_{row}.parquet'); q=q[q.mu&(q.r>r0)]; n=NM[row]/1e5; h=lambda a,z:((q.E>a)&(q.E<z)).sum()
            a=h(.3,.6); sb=h(.2,.3)+h(.6,.7); net=a-1.5*sb; en=np.sqrt(a+2.25*sb); lo=1.5*h(.2,.3)*2; 
            f=fold(row,r0,(.3,.6),'Ar'); o=fold(row,r0,(.3,.6),'all',ef='Ar'); sbs=fold(row,r0,(.2,.3),'all',ef='Ar')[0]+fold(row,r0,(.6,.7),'all',ef='Ar')[0]
            up=h(.8,1.6); fu=fold(row,r0,(.8,1.6),'notAr',ef='up')
            R.append(dict(r0=r0,row=row,Ar_raw=a/n,Ar_net=net/n,Ar_net_err=en/n,sim_all=o[0],sim_Ar_net=o[0]-1.5*sbs,ratio_raw=a/n/o[0],ratio_net=net/n/(o[0]-1.5*sbs),err_net=en/n/(o[0]-1.5*sbs),err_raw=a**.5/n/o[0],up_raw=up/n,up_sim=fu[0],ratio_up=up/n/fu[0],err_up=up**.5/n/fu[0],eff_Ar=f[0]/f[1],acc_Ar=f[1]/(g[(g.r>r0)&g.ke.between(2.9,3.25)].w.sum()/N*1e5)))
    R=pd.DataFrame(R); R.to_csv(O+'rate.csv',index=False); print(R.round(2).T.to_string())
    # low voltage and 490 V from the fit table: ratio upper / argon, r > 12, efficiency(r) and its energy dependence taken from injection
    d=pool(); d=d[d.good&d.mu]
    for s,c0 in(('low',d.S.str.startswith('low')),('lowA',d.S=='lowA'),('lowB',d.S=='lowB'),('A1A2',d.S.isin(['A1','A2']))):
        m=d.mb[c0]; a=((m>.3)&(m<.6)).sum(); sb=((m>.2)&(m<.3)).sum()+((m>.6)&(m<.7)).sum(); u=((m>.8)&(m<1.6)).sum(); net=a-1.5*sb; fA=fold('A2',12,(.3,.6),'all',ef='Ar'); sb0=fold('A2',12,(.2,.3),'all',ef='Ar')[0]+fold('A2',12,(.6,.7),'all',ef='Ar')[0]; fu=fold('A2',12,(.8,1.6),'notAr',ef='up')
        print(s,'Ar raw',a,'net %.1f+-%.1f'%(net,(a+2.25*sb)**.5),'upper',u,'upper/Ar raw %.2f+-%.2f'%(u/a,u/a*(1/u+1/a)**.5),'net %.2f+-%.2f'%(u/net,u/net*(1/u+(a+2.25*sb)/net**2)**.5),'sim %.2f / %.2f'%(fu[0]/fA[0],fu[0]/(fA[0]-1.5*sb0)))
    # distance distribution, argon window
    for row in('A1','A2'):
        q=pd.read_parquet(W+f'select/cand_{row}.parquet'); q=q[q.mu]
        for l,z,src in(('Ar',(.3,.6),'Ar'),('up',(.8,1.6),'up')):
            bb=[8,15,25,40,60,100,400]; h=np.histogram(q.r[q.E.between(*z)],bb)[0]/NM[row]*1e5; f=[fold(row,x,z,'all',ef=src)[0] for x in bb[:-1]]+[0]; f=-np.diff(f); print(row,l,'per 1e5 in r',bb,h.round(0),'sim',f.round(0),'ratio',(h/f).round(2))
