"""decay.py -- data = P x sum w exp(-d x delay) + edge: one scale and one extra death rate d per target and window; prediction for 20-40 ms (3He). -> decay.csv, decay_shape.csv"""
from wfit import *
DS=np.array([0,.03,.06,.1,.15,.2,.25,.3,.4,.5,.7,1,1.5,2.5]); T2=np.r_[T,25.12,30.2,39.81]
def spl(p,nrep=4):
    x=X[p]; rng=np.random.default_rng(4); tof=72.2985*19.5/np.sqrt(x['E0'])*1e-3; dl=np.maximum(x['ms']-tof,0); ms=x['ms']+tof*(L_TRUE/L_SIM-1); O={k:np.zeros((len(DS),2,8,len(T2)-1)) for k in WN}
    for i,b in enumerate(BARS):
        q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(nrep):
            s=smear(e,rng.normal(size=len(e)),*RP.ab(b))
            for k,(lo,hi,_1,_2) in WN.items():
                m=(s>=lo)&(s<hi)
                for j,dd in enumerate(DS): u=w[m]*np.exp(-dd*dl[q][m]); O[k][j,0,i]+=np.histogram(ms[q][m],T2,weights=u)[0]/nrep; O[k][j,1,i]+=np.histogram(ms[q][m],T2,weights=u*u)[0]/nrep
    return O
if __name__=='__main__':
    R=[]; S=[]; LH=pd.read_csv('latehall.csv')
    for p in PERS:
        O=spl(p)
        for arms in('ABCD','AC','BD'):
            for k in WN:
                d,v,e,ve=D(p,k,arms); C=[];PP=[]
                for j in range(len(DS)):
                    g,vg=O[k][j][:,bi(arms)].sum(1)[:,:9]; f=1.
                    for _ in range(4): V=v+ve+f*f*vg; f=((d-e)*g/V).sum()/(g*g/V).sum()
                    C.append(((d-e-f*g)**2/V).sum()); PP.append(f)
                C=np.array(C); g=np.linspace(0,2.5,2501); c=np.interp(g,DS,C); from scipy.interpolate import PchipInterpolator as PI; c=PI(DS,C)(g); b=c.argmin(); ok=g[c<c[b]+max(1,c[b]/7)]; P_=PI(DS,PP)(g[b]); sh=PI(DS,O[k][:,0][:,bi(arms)].sum(1))(g[b]); r=dict(per=p,arms=arms,win=k,d=g[b],lo=ok.min(),hi=ok.max(),P=P_,chi2=c[b],chi2_0=C[0],P0=PP[0])
                if p=='3He' and arms=='ABCD':
                    for a,(t,) in zip((9,10,11),((20,),(25,),(30,))):
                        q=LH[(LH.arms=='ABCD')&(LH.win==k)&((LH.t0-t).abs()<.9)&(LH.t1-LH.t0<12)]
                        if len(q): r[f'late{t}']=q.data.iloc[0]/(P_*sh[a]+q.edge.iloc[0])
                R.append(r)
                if arms=='ABCD': S.append(dict(per=p,win=k,**{f'r{i}':x for i,x in enumerate((d-e)/(P_*sh[:9]))}))
    R=pd.DataFrame(R); R.to_csv('decay.csv',index=False); S=pd.DataFrame(S); S.to_csv('decay_shape.csv',index=False); pd.set_option('display.width',220); print(R.round(2).to_string()); print(S.round(2).to_string())
