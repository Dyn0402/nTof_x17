"""roomcmp.py <tag> ... -- my room runs (.003-.6 eV) against the library (hard/mc_*, same E0 range): prompt and wandered (> 1 ms) pulses per 7e12 p in soft, step, hard at 1.008-3.6, 3.6-9, 9-19.95 ms -> roomcmp.csv"""
import sys; TAGS=sys.argv[1:]; sys.argv=sys.argv[:1]
from wfit import *
import uproot
TT=np.array([1.0079,3.6,9,19.95])
def cnt(x,nrep=4):
    rng=np.random.default_rng(4); dl=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3; O={}
    for i,b in enumerate(BARS):
        q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(nrep):
            s=smear(e,rng.normal(size=len(e)),*RP.ab(b))
            for k,(lo,hi,_1,_2) in WN.items():
                for c in(0,1): m=(s>=lo)&(s<hi)&((dl[q]>1)==c); O.setdefault((k,c),np.zeros((2,3)))[0]+=np.histogram(x['ms'][q][m],TT,weights=w[m])[0]/nrep; O[k,c][1]+=np.histogram(x['ms'][q][m],TT,weights=w[m]**2)[0]/nrep
    return O
def lib(p): x=X[p]; k=(x['E0']>=.003)&(x['E0']<.6); return {a:(v[k] if hasattr(v,'__len__') and len(v)==len(k) else v) for a,v in x.items()}
def mine(tag,n):
    a=uproot.open(f'sim/{tag}_clu.root')['clu'].arrays(['p','arm','t','kind','Z','E0'],library='np'); a['ms']=a['t']/1e6; a['w']=np.full(len(a['t']),ana.npulse(.003,.6)/n); return a
if __name__=='__main__':
    R=[]
    for t in ['lib_none','lib_B4C','lib_3He']+TAGS:
        nm,_,n=t.partition(':'); O=cnt(lib(nm[4:])) if nm[:4]=='lib_' else cnt(mine(nm,float(n or 1e6)))
        for (k,c),v in O.items(): R.append(dict(tag=nm,win=k,part=('prompt','wandered')[c],sum=v[0].sum(),err=v[1].sum()**.5,**{f'b{i}':v[0][i] for i in range(3)},**{f'e{i}':v[1][i]**.5 for i in range(3)}))
    R=pd.DataFrame(R); R.to_csv('roomcmp.csv',index=False); print(R[R.win!='e25_3'].sort_values(['win','part'],kind='stable').round(1).to_string())
