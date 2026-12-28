"""ana.py <dir with <tag>_clu.root ...> <jobs.sub ...> -- observables per nominal pulse (7e12 p) against early's data.
Weights: neutrons per pulse in the energy window of the job (ear2_beam/flux.py, corrected for 2026) / neutrons simulated.
Plastic singles: every bar on its own, 1.0-1.75 and 3-7 MeV, 1.0079-20.3 ms (early/mcdata.py), smearing 6 %/sqrt(E). Trigger: wall group > 0.3 MeV and bar > EDGE of the arm (escale), or > 2.4 MeV (early)."""
import sys,glob,re,os,numpy as np,pandas as pd,uproot
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux
NF,EF=flux.per_pulse(); C=np.r_[0,np.cumsum(NF)]; T0,T1=1.0079,20.2771
def halo_n(opt,a,b):      # --halo source: sum of w (particles per 7e12 p) inside the energy window
    f=opt.split('@'); s=np.load('/media/ucla/work/ntof_pass2/holistic3/room/src/'+os.path.basename(f[f.index('--halo')+1])); ty=f[f.index('--halo-type')+1] if '--halo-type' in f else 'n'
    k=(s['E']*1e6>=a)&(s['E']*1e6<b)&(s['uz']>0); k&=(s['pdg']=={'n':2112,'g':22}[ty]) if ty!='all' else True; return float(s['w'][k].sum())
def npulse(a,b): return np.diff(np.interp(np.log([a,b]),np.log(EF),C))[0]
EDGE={0:(2.78,2.14),1:(1.67,2.40),2:(3.07,2.92),3:(2.12,2.38)}     # D B A C, plastic edges [MeV], escale second version
AR='DBAC'; rng=np.random.default_rng(5)
def jobs(subs):
    J={}
    for s in subs:
        for l in open(s):
            f=l.split()
            if len(f)==8 and f[1].isdigit(): J[f[0]]=dict(n=int(f[1]),lo=float(f[3]),hi=float(f[4]),target=f[5],room=f[6],opt=f[7])
    return J
def clu(fn):
    t=uproot.open(fn)['clu']; a=t.arrays(library='np'); d=pd.DataFrame({k:v for k,v in a.items() if v.ndim==1})
    G,P=a['g'],a['p']; sm=lambda x:x*(1+.06*rng.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05)))
    G,P=sm(G),sm(P)
    for i in range(4): d[f'g{i}']=G[:,i]
    d['p0'],d['p1']=P[:,0],P[:,1]; d['gm']=G.max(1); d['pm']=P.max(1); d['ms']=d.t/1e6
    ed=np.array([EDGE[a_] for a_ in range(4)])[d.arm]; d['trig']=(d.gm>.3)&((d.p0>ed[:,0])|(d.p1>ed[:,1])); d['trig24']=(d.gm>.3)&(d.pm>2.4); return d
def obs(d,t0=T0,t1=T1):
    q=d[(d.ms>=t0)&(d.ms<t1)&(d.kind!=3)]; H=((q[['p0','p1']]>1)&(q[['p0','p1']]<1.75)).sum(1); h=((q[['p0','p1']]>3)&(q[['p0','p1']]<7)).sum(1)
    tr=q.trig; far=tr&(q.ntr>0)&(q.dca>60)
    return pd.Series(dict(H=H.sum(),hard=h.sum(),trig=tr.sum(),trig24=q.trig24.sum(),track=(tr&(q.ntr>0)).sum(),far=far.sum()))
if __name__=='__main__':
    D,subs=sys.argv[1],sys.argv[2:]; J=jobs(subs); R=[]
    for t,j in J.items():
        f=f'{D}/{t}_clu.root'
        if not os.path.exists(f): continue
        o=obs(clu(f)); N=halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else npulse(j['lo'],j['hi']); R.append(dict(tag=t,target=j['target'],room=j['room'],opt=j['opt'],lo=j['lo'],hi=j['hi'],n=j['n'],N=N,**o))
    R=pd.DataFrame(R); K=['H','hard','trig','trig24','track','far']; g=R.groupby(['target','room','opt','lo','hi']).agg(dict(n='sum',N='first',**{k:'sum' for k in K})).reset_index()
    for k in K: g['e_'+k]=np.sqrt(np.maximum(g[k],1))*g.N/g.n; g[k]=g[k]*g.N/g.n
    pd.set_option('display.width',250); pd.set_option('display.max_columns',40); print(g.round(2).to_string(index=False))
    s=g.groupby(['target','room','opt']).agg(**{k:(k,'sum') for k in K},**{'e_'+k:('e_'+k,lambda x:(x**2).sum()**.5) for k in K},lo=('lo','min'),hi=('hi','max'),bins=('lo','size')).round(1); print(s.to_string())
    g.to_csv(D+'/obs_decades.csv',index=False)
