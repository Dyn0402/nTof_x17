"""eff478.py -- how well is the ABSOLUTE 478 keV rate known? Slopes of the counts in .20-.30 MeV against energy scale and width; bars; background ratio. Uses slow/mon2.py. -> eff478.csv"""
import io,contextlib,os
os.chdir('/media/ucla/work/ntof_pass2/holistic5/slow'); s=open('mon2.py').read().split("if __name__")[0].replace("O.to_csv('mon2.csv',index=False)","").replace("glob.glob('sim/","glob.glob('/media/ucla/work/ntof_pass2/holistic5/slow/sim/")
exec(s); os.chdir('/media/ucla/work/ntof_pass2/holistic5/direct'); good=['A1','A2','B1','B2','C1','C2','D1','D2']; j0,j1=3,7; R=[]
k=(ms>TM[j0])&(ms<TM[j1])
for b in good:
    q=k&(X['arm']=='DBAC'.index(b[0]))&(X['p'][:,int(b[1])-1]>1e-3); e=X['p'][q,int(b[1])-1]; r=np.random.default_rng(7); sm=[(smear(e,r.normal(size=q.sum()),*RP.ab(b)),w[q]) for _ in range(8)]
    N=lambda lo,hi,wd=1.:sum(ww_[(s_>lo)&(s_<hi)].sum() for s_,ww_ in sm)/8
    sg=[smear(e,r.normal(size=q.sum()),RP.ab(b)[0]*1.15,RP.ab(b)[1]*1.15) for _ in range(8)]; Nw=sum(w[q][(s_>.2)&(s_<.3)].sum() for s_ in sg)/8
    dat=lambda sc:[raw('B4C',b,(a*sc,c*sc))[0][j0:j1].sum() for a,c in(W,SB)]; non=lambda sc:[raw('none',b,(a*sc,c*sc))[0][j0:j1].sum() for a,c in(W,SB)]
    row=dict(bar=b,mV_lo=m(np.array([.2]),b,'B4C')[0])
    for sc in(.95,.975,1.,1.025,1.05): d,s_=dat(sc); n,ns=non(sc); g,gs=N(*W),N(*SB); rr=n/ns; row[f'r{sc}']=(d-1.5*s_)/(g-1.5*gs); row[f'rn{sc}']=(d-rr*s_)/(g-rr*gs)
    row['WSnone']=rr; row['wid15']=Nw/N(*W); row['raw']=dat(1.)[0]/N(*W); row['side_share']=dat(1.)[1]/dat(1.)[0]; R.append(row)
R=pd.DataFrame(R); R.to_csv('eff478.csv',index=False); print(R.round(2).to_string()); g=R[R.bar.isin(['A1','A2','B2','C1','D1'])]; print('mean good',g.mean(numeric_only=True).round(3).to_dict()); print('rms',g.std(numeric_only=True).round(3).to_dict())
