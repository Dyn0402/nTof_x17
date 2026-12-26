"""stage1.py -- each sample alone with a linear response: local scale k [mV per MeV of light] and resolution at that energy. The steepest-fall estimator of `early` on the same simulation. -> stage1.csv"""
from ll import *; from scipy.optimize import minimize
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa'); from srccal_runs import SOURCE_MAP,RUNS
Z={r:np.load(H+f'src/33_srccal_{r}.npz',allow_pickle=True) for r in RUNS}; LE=Z[RUNS[0]]['lin_edges']; rng=np.random.default_rng(1)
def srcdata(bar,s):
    A=bar[0]; j=int(bar[1])-1; name=A+'LR'[j]; dark=[r for r in RUNS if all(v is None or v[0]!=A for v in SOURCE_MAP[r].values())]; nd=sum(int(Z[r]['n_triggers']) for r in dark); bg=sum(Z[r][f'PSS{A}_lin'][j].astype(float) for r in dark); rs=[r for r in RUNS if SOURCE_MAP[r][s]==name]; h=sum(Z[r][f'PSS{A}_lin'][j].astype(float) for r in rs); f=sum(int(Z[r]['n_triggers']) for r in rs)/nd; return h-bg*f,h+bg*f*f
D=np.load(H+'red/singles.npz'); X=D['X']; run=D['meta'][:,0].astype(int); CA=pd.read_parquet(H+'red/cand.parquet',filters=[('t','>',40.)]); CO=pd.read_parquet(H+'red/cosm.parquet')
SC=['s0','s1','s2','s3']; nb=D['meta'][:,2].sum()
def wallok(c): return (c[SC].to_numpy()>1.15*np.array([[EW[f'{a}{g}'] for g in(1,2,3,4)] for a in ARM])[c.arm.to_numpy(int)]).any(1)
CA=CA[wallok(CA)]; CO=CO[wallok(CO)]
def b12data(bar,ed,runs=None):
    a=ARM.index(bar[0]); p,o=f'p{bar[1]}',f'p{3-int(bar[1])}'; kb,ko=K0[bar],K0[bar[0]+str(3-int(bar[1]))]; f=lambda c:c[p][(c.arm==a)&(c[p]/kb>c[o]/ko)].to_numpy()
    c=CA if runs is None else CA[CA.run.isin(runs)]; n=nb if runs is None else D['meta'][np.isin(run,runs),2].sum(); h=hist(f(c),ed); s=n*38./CO.ms_total.iloc[0]; hc=hist(f(CO),ed); return h-s*hc,h+s*s*hc
if __name__=='__main__':
    S={}; S['cs']=bars(sim('cs_Lb')[0],[2],'L'); S['y']=bars(sim('y_Lb')[0],[2],'L'); S['csf']=bars(sim('cs_Lf')[0],[2],'L'); S['yf']=bars(sim('y_Lf')[0],[2],'L'); S['hp']=bars(sim('h_plas')[0]); S['hard']=bars(sim('hard_board','hard_front')[0]) if len(sim('hard_board')[0]) else np.stack([np.linspace(.1,7,40000)]*2+[np.zeros(40000)]*8,1); b12=sim('b12_[0-9]')[0]; print({k:len(v) for k,v in S.items()},len(b12))
    inv_s={v:k for k,v in SIM.items()}; R=[]
    def fit(y,v,ed,tm,k0,lo,hi,flat=False):
        c=.5*(ed[1:]+ed[:-1]); m=(ed[:-1]>=lo*k0)&(ed[1:]<=hi*k0); zz=[rng.normal(size=(4,len(t))) for t in tm]
        def mod(p): return [hist(mv(smear(light(t),z,p[1],0),p[0],0).ravel(),ed,4)[m] for t,z in zip(tm,zz)]+([np.ones(m.sum())] if flat else [])
        def c2(p):
            if not(.4*k0<p[0]<1.8*k0 and 0<=p[1]<.4): return 1e9
            T=mod(p); return nnls2(y[m],v[m]+(.01*y[m])**2+1,T)[1]
        b=min((minimize(c2,[k0*f,r],method='Nelder-Mead',options=dict(xatol=.01,fatol=.1,initial_simplex=[[k0*f,r],[k0*f*1.08,r],[k0*f,r*1.4]])) for f in(.85,1.,1.15) for r in(.08,.16)),key=lambda q:q.fun); return b.x[0],b.x[1],b.fun,m.sum()-3
    for b in BARS:
        k0=K0[b]; rows=[]
        y,v=srcdata(b,'Cs137'); e4=LE[::2]; y2,v2=y.reshape(-1,2).sum(1),v.reshape(-1,2).sum(1)
        for n,t in(('Cs 0.48',S['cs']),('Cs front',S['csf'])): rows.append((n,.45,*fit(y2,v2,e4,[t],k0,.32,.62)))
        y,v=srcdata(b,'Y88'); e4=LE[::4]; y2,v2=y.reshape(-1,4).sum(1),v.reshape(-1,4).sum(1)
        for n,t in(('Y 0.70',S['y']),('Y front',S['yf'])): rows.append((n,.7,*fit(y2,v2,e4,[t],k0,.5,1.)))
        rows.append(('Y 1.61',1.6,*fit(y2,v2,e4,[S['y']],k0,1.1,2.1)))
        i=BARS.index(b); y=X[:,i,1:4].sum((0,1)).astype(float); w=max(int(k0/20),1); n=1000//w*w; y2=y[:n].reshape(-1,w).sum(1); ed=np.arange(0,n+1,w).astype(float); rows.append(('H 1.99',1.95,*fit(y2,y2,ed,[S['hp'],S['hard']],k0,1.2,2.9)))
        sb=bars(b12,[inv_s[ARM.index(b[0])]],'LR'[int(b[1])-1]); sb=sb[sb[:,0]>sb[:,7]]; W=b12[sb[:,9].astype(int)][:,[17,20,23,26]].max(1); sb=sb[W>.36]
        for n,lo,hi in(('B12 1-3',1.,3.),('B12 3-5',3.,5.),('B12 4-8',4.,8.)): ed=np.linspace(lo*k0,hi*k0,26); y,v=b12data(b,ed); rows.append((n,(lo+hi)/2,*fit(y,v,ed,[sb],k0,lo*.999,hi*1.001)))
        for r in rows: R.append(dict(bar=b,sample=r[0],E=r[1],k=r[2],res=r[3],chi2=r[4],ndf=r[5]))
    R=pd.DataFrame(R); R.to_csv(H+'stage1.csv',index=False); pd.set_option('display.width',200); o=list(dict.fromkeys(R['sample'])); print(R.pivot(index='bar',columns='sample',values='k')[o].round(1).to_string()); print(R.pivot(index='bar',columns='sample',values='res')[o].round(3).to_string()); print((R.assign(x=R.chi2/R.ndf)).pivot(index='bar',columns='sample',values='x')[o].round(1).to_string()); print(KMU)
