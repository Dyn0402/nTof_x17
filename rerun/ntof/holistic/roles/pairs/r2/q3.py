"""r2/q3.py -- capture prediction refolded.  Truth strata (lone / near / pair) at scint's per-bar and per-group edges from the library, response per stratum from the digitised samples (reconstructed tracks matched to true electrons, same cuts), checked on 12B where the digitised answer is known."""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs']
from lib import *; import json,glob; from pathlib import Path; from sept26_prelim_analysis import same_chamber_g4 as G
W=Path('/media/ucla/work/ntof_pass2'); ED=pd.read_csv(W/'holistic/scint/edges_final.csv'); ED['key']=ED.kind.str[0]+ED.ch; ED=ED.set_index('key'); A4={'A':2,'C':3}; rng=np.random.default_rng(7); SE=np.array([0,24,40,80,400.])
Z=pd.concat([pd.read_parquet(f) for f in sorted((W/'g4lib2/parts_b12').glob('*.parquet'))[:20]],ignore_index=True); FR={k:G.frame(Z,k)[0] for k in range(4)}
def prep(L):
    L=L[(L.w_max-L.w_min)>=20].copy(); O=[]
    for k in range(4):
        q=L[L.arm==k].copy(); d=np.c_[q.px0,q.py0,q.pz0]@FR[k].T; q['tu'],q['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; q['um'],q['vm']=q.u0+q.tu*(35.1-q.w0),q.v0+q.tv*(35.1-q.w0); O.append(q)
    q=pd.concat(O); q['ins']=(q.tu.abs()<.5)&(q.tv.abs()<.5); q['up']=q.um+q.tu*(413-239.6); q['uw']=q.um+q.tu*(331-239.6); return q
def edges(ch,var=0,seed=None,swap=False):
    """plastic (2) and wall (4) edges in MeV; var: common shift in units of the error; seed: independent throws"""
    p=np.array([ED.edge_MeV[f'p{ch}{i}']+var*ED.edge_MeV_err[f'p{ch}{i}'] for i in(1,2)]); w=np.array([ED.edge_MeV[f'w{ch}{i}']+var*ED.edge_MeV_err[f'w{ch}{i}'] for i in(1,2,3,4)])
    if seed is not None: r=np.random.default_rng(seed); p=p+r.normal(size=2)*[ED.edge_MeV_err[f'p{ch}{i}'] for i in(1,2)]; w=w+r.normal(size=4)*[ED.edge_MeV_err[f'w{ch}{i}'] for i in(1,2,3,4)]
    return (p[::-1],w[::-1]) if swap else (p,w)
def strata(q,ch,**k):
    """events (all four chambers, same local geometry) that pass chamber ch's edges, with stratum and true separation"""
    p,w=edges(ch,**k); g=q.sort_values('plas_eV',ascending=False).groupby(['file','event','arm']); f=g.agg(up=('up','first'),uw=('uw','first'),P=('plas_bar_eV','max'),Wl=('wall_bar_eV','max'),n=('ins','size'),k=('ins','sum')); f['cap']=g.cap.first() if 'cap' in q else 'x'
    f=f[(f.P>=1e6*p[(f.up>0).astype(int)])&(f.Wl>=1e6*w[np.clip(((f.uw+200)//100).astype(int),0,3)])&(f.k>=1)]; f['kind']=np.where(f.k>=2,'pair',np.where(f.n>=2,'near','lone')); return f
if __name__=='__main__':
    L,_=G.load(W/'g4lib2/parts_lib'); q=prep(L); q['src']=np.where(q.cap.astype(str).str.contains('elsewhere'),'elsewhere','capsule')
    b=prep(pd.concat([pd.read_parquet(f).assign(file=os.path.basename(f)) for f in sorted((W/'g4lib2/parts_b12').glob('*.parquet'))])); O=[]
    for ch in 'AC':
        for nm,Q in (('captures',q),('captures capsule',q[q.src=='capsule']),('captures elsewhere',q[q.src=='elsewhere']),('12B capsule',b)):
            for lab,k in (('final',{}),('-1 sigma',dict(var=-1)),('+1 sigma',dict(var=1)),('bars swapped',dict(swap=True))):
                f=strata(Q,ch,**k); n=len(f); v=f.kind.value_counts(); O.append(dict(ch=ch,source=nm,edges=lab,tracked=n,pair=100*v.get('pair',0)/n,e=100*v.get('pair',0)**.5/n,near=100*v.get('near',0)/n))
    O=pd.DataFrame(O); print(O.round(2).to_string()); O.to_csv(H+'r2/q3_strata.csv',index=False)
