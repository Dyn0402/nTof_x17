"""sig.py -- acceptance of X17 (16.9 MeV, 21.04 MeV transition = 0.6 MeV neutrons, 4.9 ps) and of internal pairs (Born E1, opened > 90 deg) in our geometry, perfect chambers and with the measured track efficiencies. -> accept.csv"""
from occlib import *
import itertools; EFF=dict(A=.889,B=.2,C=.854,D=.630); rng=np.random.default_rng(4); R=[]
def events(tag):
    r=uproot.open(U+f'out/{tag}_clu.root'); g,d=[pd.DataFrame({(c+(str(j) if v.ndim>1 else '')):(v[:,j] if v.ndim>1 else v) for c,v in r[k].arrays(library='np').items() for j in range(v.shape[1] if v.ndim>1 else 1)}) for k in('ogas','odet')]
    d['mV']=0.
    for a in range(4):
        for k in range(4): q=(d.arm==a)&(d.det==k); d.loc[q,'mV']=sc.smear_wall_mV(d.e[q].to_numpy(),f'{G[a]}{k+1}',rng) if q.any() else 0
        for b in(0,1): q=(d.arm==a)&(d.det==4+b); d.loc[q,'mV']=sc.smear_mV(d.e[q].to_numpy(),f'{G[a]}{b+1}',rng,period='pre') if q.any() else 0
    w=d[d.det<4].groupby(['ev','arm']).mV.max(); p=d[d.det.isin([4,5])].groupby(['ev','arm']).mV.max(); pe=d[d.det.isin([4,5])].groupby(['ev','arm']).e.max(); g=g[(g.pdg.abs()==11)&((g.a2-g.b2).abs()>20)].sort_values('e').copy(); P,D,L=line(g); g['dca'],g['h']=dca_axis(P,D); g[['dx','dy','dz']]=D; g=g.sort_values('dca').drop_duplicates(['ev','arm']).set_index(['ev','arm'])
    g['w']=w.reindex(g.index).fillna(0); g['p']=p.reindex(g.index).fillna(0); g['pe']=pe.reindex(g.index).fillna(0); g=g.reset_index(); n=g.arm.map(lambda a:G[a]); g['tr']=(g.w>n.map(AW))&(g.p>n.map(PT)); g['ok']=(g.dca<20)&(g.h.abs()<45); g['n']=n; return g
SEL={'two tracks':lambda m:m.ok_x,'S1 both walls':lambda m:m.wl_x&m.wl_y,'S2 one trigger, other wall':lambda m:m.wl_x&m.wl_y&(m.tr_x|m.tr_y),'S3 both triggers':lambda m:m.tr_x&m.tr_y,'S3, both plastics > 5 MeV':lambda m:m.tr_x&m.tr_y&(m.pe_x>5)&(m.pe_y>5)}
if __name__=='__main__':
    for tag,lab in(('q_x17','X17'),('q_ipc','IPC E1 > 90 deg')):
        N=20000; g=events(tag); g['wl']=g.w>g.n.map(AW); k=g[g.ok]; m=k.merge(k,on='ev'); m=m[m.arm_x<m.arm_y]; th=np.degrees(np.arccos(np.clip(m.dx_x*m.dx_y+m.dy_x*m.dy_y+m.dz_x*m.dz_y,-1,1))); e=m.n_x.map(EFF)*m.n_y.map(EFF); ac=m.n_x.isin(['A','C'])&m.n_y.isin(['A','C'])
        for c,f in SEL.items():
            for lab2,s in(('all',th>0),('100-140',(th>100)&(th<140))):
                x=(f(m)&s).to_numpy(); R.append(dict(sample=lab,sel=c,angle=lab2,per1000=1e3*x.sum()/N,err=1e3*x.sum()**.5/N,AC=1e3*(x&ac).sum()/N,with_eff=1e3*(x*e).sum()/N,AC_eff=1e3*(x*e*ac).sum()/N))
    R=pd.DataFrame(R); R.to_csv('../accept.csv',index=False); pd.set_option('display.width',200); print(R.round(3).to_string())
