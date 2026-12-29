"""closure.py -- (1) 12B decays per 7e12 protons against the energy cut, as xs/meas.py, for the old tables and for the responses of rfit.py; (2) data / Geant4 per energy band, all bars. Response fitted on one half is applied to the other half ('cross'). -> closure.csv, bands.csv"""
from sl import *; import rfit as F
GB=F.GB; CUT=('hw',3.3,4.,5.,6.,7.); EB=np.array([3.3,4,4.5,5,5.5,6,6.5,7,8,10]); PEDG={}
class Old:                                          # tables of xs (scale without the sheet)
    def f(s,L,b): r=NEW.loc[b]; return r.k*L/(1+r.c*L)
    def ab(s,b): return NEW.a[b],NEW.b[b]
class New:
    def __init__(s,h,shp,opt=''): s.R=pd.read_csv(HERE+f'resp_{h}_{shp}{opt}.csv').set_index('bar'); s.shp=shp
    def f(s,L,b): r=s.R.loc[b]; return F.f(L,(r.k,r.c,r.L0),s.shp)
    def ab(s,b): return s.R.a[b],s.R.b[b]
class OldB(Old):                                    # old scale, new width
    def __init__(s,n): s.n=n
    def ab(s,b): return s.n.ab(b)
class NewB(New):                                    # new scale, old width
    def ab(s,b): return NEW.a[b],NEW.b[b]
def sel(half,cos=False):
    return (_c if cos else (_d if half is None else _d[_d.run%2==half]))
import sl; _d=sl._D; _c=sl._C
_cl={}
def simsig(tag,a,ab1,ab2):
    k=(tag,a)
    if k not in _cl:
        x,n=ssim(tag); x=x[x.arm==G4[a]]; r=np.random.default_rng(3); W=np.concatenate([np.stack([S.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{a}{i+1}',r) for i in range(4)],1) for _ in range(KW)]); ok1=(W>=EW[a]).any(1); ok2=(W>=1.15*EW[a]).any(1); P=np.tile(x[['pL','pR']].to_numpy(float),(KW,1)); _cl[k]=(P[ok1],ok2[ok1],r.normal(size=(ok1.sum(),2)),n*KW)
    P,ok2,z,n=_cl[k]; return np.stack([np.where(P[:,i]>0,S._pearson(P[:,i]*S.LE,z[:,i],*ab),0.) for i,ab in enumerate((ab1,ab2))],1),ok2,n
def run(resp,half,share=.186,wn='field',case='drawn',t=(40.,74.),cosg=True):
    q=Q if half is None else Q[Q.run%2==half]; s=q.q.sum()*TF(*t); fo=q.nb.sum()*(t[1]-t[0])/sl._X['cos_live_ms']; out={}; o2={}
    for i,a in enumerate(ARM):
        b=[a+'1',a+'2']; D=sel(half); D=D[(D.arm==i)&(D.t>t[0])&(D.t<t[1])]; C=_c[_c.arm==i]; gm=np.array([GB[x] if cosg else 1. for x in b])
        L={k:simsig(k,a,resp.ab(b[0]),resp.ab(b[1])) for k in[case]+list(W0[wn])}; mV={k:np.stack([resp.f(v[0][:,j],b[j]) for j in(0,1)],1) for k,v in L.items()}; dp,cp=D[['p1','p2']].to_numpy(),C[['p1','p2']].to_numpy()*gm; dw,cw=D[['s0','s1','s2','s3']].to_numpy(),C[['s0','s1','s2','s3']].to_numpy()
        for c in CUT:
            p=np.array([EDG[x] if c=='hw' else max(float(resp.f(c*S.LE,x)),EDG[x]) for x in b]); wf=1. if c=='hw' else 1.15; n=lambda P,W:((P>=p).any(1)&(W>=wf*EW[a]).any(1)).sum(); nd,nc=n(dp,dw),n(cp,cw); m={k:((mV[k]>=p).any(1)&(L[k][1] if c!='hw' else True)).sum()/L[k][2] for k in L}
            out[a,c]=((nd-fo*nc)/s,(nd+fo*fo*nc)**.5/s,m[case],sum(W0[wn][k]*m[k] for k in W0[wn]))
        for j in(0,1):                              # bands by leading bar
            lead=lambda P:(P[:,j]/EDG[b[j]]>P[:,1-j]/EDG[b[1-j]]); ed=resp.f(EB*S.LE,b[j]); hd=np.histogram(dp[lead(dp)&(dw>=1.15*EW[a]).any(1),j],ed)[0]; hc=np.histogram(cp[lead(cp)&(cw>=1.15*EW[a]).any(1),j],ed)[0]; h={k:np.histogram(mV[k][lead(mV[k])&L[k][1],j],ed)[0]/L[k][2] for k in L}; o2[b[j]]=((hd-fo*hc)/s,(hd+fo*fo*hc)**.5/s,h[case],sum(W0[wn][k]*h[k] for k in W0[wn]))
    fs=share*sum(out[a,'hw'][0] for a in ARM)/sum(out[a,'hw'][3] for a in ARM); N={c:np.mean([(out[a,c][0]-fs*out[a,c][3])/out[a,c][2] for a in ARM]) for c in CUT}; e={c:np.sqrt(sum((out[a,c][1]/out[a,c][2])**2 for a in ARM))/4 for c in CUT}; Na={a:{c:(out[a,c][0]-fs*out[a,c][3])/out[a,c][2] for c in CUT} for a in ARM}
    bd={b:((v[0]-fs*v[3])/v[2],v[1]/v[2],v[2]) for b,v in o2.items()}; return N,e,Na,bd,o2,fs
if __name__=='__main__':
    R=[];B=[]; n2h,n2k=New(2,'H'),New(2,'K')
    V=[('old tables',Old(),None),('old scale, new width',OldB(n2k),None),('new scale (K), old width',NewB(2,'K'),None),('new H',n2h,None),('new K',n2k,None),('old, even',Old(),0),('old, odd',Old(),1),('K from odd on even',New(1,'K'),0),('K from even on odd',New(0,'K'),1),('H from odd on even',New(1,'H'),0),('H from even on odd',New(0,'H'),1)]
    for nm,r,h in V:
        for case in('drawn','B2'):
            for sh in(.15,.186,.26):
                if (sh!=.186 or case=='B2') and h is not None: continue
                N,e,Na,bd,o2,fs=run(r,h,sh,case=case); R.append(dict(v=nm,case=case,share=sh,**{str(c):N[c] for c in CUT},**{f'r{c}':N[c]/N['hw'] for c in CUT},**{f'e{c}':e[c]/N['hw'] for c in CUT}))
                if case=='drawn' and sh==.186:
                    for b,(x,ex,m) in bd.items():
                        y=o2[b]; n0=(y[0]-fs*y[3])[:3].sum()/y[2][:3].sum(); B+=[dict(v=nm,bar=b,lo=EB[i],hi=EB[i+1],r=x[i]/n0,er=ex[i]/n0,data=y[0][i],out=fs*y[3][i],sim=y[2][i]*n0) for i in range(len(x))]
    R=pd.DataFrame(R); R.to_csv('closure.csv',index=False); print(R[['v','case','share','hw']+[f'r{c}' for c in CUT[1:]]+['e5.0','e6.0','e7.0']].round(3).to_string(index=False)); B=pd.DataFrame(B); B.to_csv('bands.csv',index=False)
    for v in('old tables','new K','new H'): x=B[B.v==v]; print(v); print(x.pivot(index='bar',columns='lo',values='r').round(3).to_string()); g=x.groupby('lo'); print('all',(((g.data.sum()-g.out.sum())/g.sim.sum()).round(3)).to_dict())
