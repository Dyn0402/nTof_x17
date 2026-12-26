"""toys.py NTOY -- closure: pseudo-data from the fitted model with a DIFFERENT, known lifetime (27.00 and 31.00 ms), same statistics, fitted with the same code (not blinded: the truth is mine)"""
import main12b as m; from fit import *
import sys
N=int(sys.argv[1]) if len(sys.argv)>1 else 200; rng=np.random.default_rng(7); sH,sL=m.slow(m.H)[0],m.slow(m.L)[0]; rows=[]
gH=get(m.H,t0=m.T0H); gL=get(m.L,t0=m.T0L); shp=m.capshape(m.T0H); fH=fitH(gH,shape=shp,slow=sH); fL=fitL(gL,slow=sL)
def toy(g,tau,kind):
    T=g['T']; dt=np.diff(T)*1e-3*g['nb']; o=fH if kind=='H' else fL; N0=(g['n']-g['cos']-smooth(g['acc'])).sum(); base=g['cos']+(sH if kind=='H' else sL)*dt+smooth(g['acc']); cap=(shp/shp.sum()*N0*max(o['p'][3],0)) if kind=='H' else tail(T,o['p'][4]*5,T[0])*o['p'][3]*N0/500
    return base+cap+P(T,tau)/P(T,tau).sum()*N0*o['p'][0]
for tau in(27.,31.):
    for k in range(N):
        for kind,g in(('H',gH),('L',gL)):
            h=dict(g); h['n']=rng.poisson(toy(g,tau,kind)).astype(float); h['cos']=g['cos']*(1+rng.normal()*g['ecos'])
            for lab,o in ((kind+' leak',fitH(h,shape=shp,slow=sH)),(kind,fitH(h,slow=sH))) if kind=='H' else ((kind,fitL(h,slow=sL)),): rows.append(dict(s=lab,true=tau,tau=o['tau'],err=o['err'],p=(o['tau']-tau)/o['err'],chi2=o['chi2']/o['ndf']))
R=pd.DataFrame(rows); G=R.groupby(['s','true']).agg(mean=('tau','mean'),sd=('tau','std'),err=('err','median'),pull=('p','mean'),pullsd=('p','std'),chi2=('chi2','mean'),n=('p','size')).reset_index(); G['bias']=G['mean']-G.true; G['ebias']=G.sd/G.n**.5; G.to_csv('toys.csv',index=False); print(G.round(4).to_string())
