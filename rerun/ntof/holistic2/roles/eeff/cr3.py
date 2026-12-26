"""cr3.py -- tag and probe with A-C crossing electrons, random tags and random probes measured and subtracted.
Tag: gated track of one chamber, line misses the capsule axis by > SMIN mm, points into the fiducial area of the other.  Probe: wall group + bar of the other arm within 10 ns of the trigger, at the place the line predicts.
ON  : tag arrival time in IN window.   R1 (random tag tracks): tag arrival time in LATE window, scaled by the ratio of effective widths (tarr.py).
R2 (random probe pair, tag arm triggered): probe pair at 60..560 ns, scaled by 20/500, tag in IN window and tag arm the trigger.
Place: the correlated part that is not one crossing particle (mismatched place) is subtracted with the share of matched places of unrelated pairs, f_mix (tags combined with probe pairs of other events of the same ms and class).
pass = gated track of the probe chamber within 150 mm of the prediction (scattering of slow early electrons: cr4.py; 70 mm as a variation)."""
from lib import *
IN={'A':(-60,150),'C':(-60,180)}; LT=(230,430)
def ratio(sl=None):
    d=pd.read_parquet('cache/tarr.parquet'); o={}
    for a in 'AC':
        g=d[d.arm==a]; b=np.digitize(g.x,np.arange(-600,601,50))-1; ok=(b>=0)&(b<24); g=g[ok]; b=b[ok]; tot=np.bincount(b,minlength=24)
        # rows below -600 and above 600 contain accidental walls only; their level is the pedestal of accidental association
        ped=lambda w:((d.arm==a)&(d.x>-1000)&(d.x<-800)&w(d.t_arr_ns)).sum()/4
        wi=lambda t:(t>IN[a][0])&(t<IN[a][1]); wl=lambda t:(t>LT[0])&(t<LT[1]); ni=np.bincount(b,wi(g.t_arr_ns),minlength=24)-ped(wi); nl=np.bincount(b,wl(g.t_arr_ns),minlength=24)-ped(wl)
        o[a]=(ni.sum()/nl.sum(),ni.sum()/nl.sum()*np.sqrt(1/ni.sum()+1/nl.sum()))
    return o
def load(smin=40,dmax=150):
    d=pd.read_parquet('cache/xsel.parquet'); d=d[d.fid&((d.s.abs()>smin) if smin>=0 else (d.s.abs()<-smin))].copy()
    lo=d.arm.map({a:IN[a][0] for a in 'AC'}); hi=d.arm.map({a:IN[a][1] for a in 'AC'}); d['tin']=(d.t_arr_ns>lo)&(d.t_arr_ns<hi); d['tlt']=(d.t_arr_ns>LT[0])&(d.t_arr_ns<LT[1]); d['hit']=d.dd<dmax; d['trt']=np.where(d.arm=='A',d.trig_A,d.trig_C); return d
def fmix(g,rng):
    """probability that an unrelated pair matches the place: tags of the slice against pairs of other events"""
    a=g[g.tin&(g.pb_on>0)]; 
    if len(a)<3: return .25
    p=np.concatenate([rng.permutation(len(a)) for _ in range(20)]); i=np.tile(np.arange(len(a)),20); ok=p!=i; return ((a.pb_on.to_numpy()[p[ok]]&a.mp.to_numpy()[i[ok]])>0).mean()
RR=None
def counts(g,a):
    """a = tag arm. returns dict of raw counts and random-subtracted matched/mismatched, passed/all"""
    r=RR[a][0]; o={}
    for nm,h in (('n',slice(None)),('h',None)):
        x=g if nm=='n' else g[g.hit]
        for m,c in (('M','P_on'),('X','N_on')):
            c2='P_off' if m=='M' else 'N_off'
            on=(x.tin&x[c]).sum(); r1=(x.tlt&x[c]).sum(); r2=(x.tin&x.trt&x[c2]&~x[c]).sum()
            o[nm+m]=on; o[nm+m+'r']=r1*r+r2*.04; o[nm+m+'v']=on+r1*r*r+r2*.04**2
    return o
def eff(o,f):
    k=f/(1-f)                     # matched per mismatched for unrelated pairs
    NM,NX=o['nM']-o['nMr'],o['nX']-o['nXr']; HM,HX=o['hM']-o['hMr'],o['hX']-o['hXr']
    # true crossers: matched except a share eps found at another place (late, near threshold: 0.0-0.1); eps cancels in the ratio to late to first order
    N=NM-k*NX; H=HM-k*HX; vN=o['nMv']+k*k*o['nXv']; vH=o['hMv']+k*k*o['hXv']; e=H/N if N>0 else np.nan
    var=(vH*(1-e)**2+max(vN-vH,0)*e*e)/N**2 if N>0 else np.nan; return N,H,e,np.sqrt(var)
def table(d,edges,sel=None):
    rng=np.random.default_rng(1); R=[]
    for p,a in (('A','C'),('C','A')):
        for c in (0,1):
            for lo,hi in zip(edges[:-1],edges[1:]):
                g=d[(d.probe==p)&(d.ded==bool(c))&(d.ms>=lo)&(d.ms<hi)]; o=counts(g,a); f=fmix(g,rng); N,H,e,s=eff(o,f); R.append(dict(probe=p,ded=c,lo=lo,hi=hi,raw=o['nM'],rnd=o['nMr'],mis=o['nX'],misr=o['nXr'],hit=o['hM'],fmix=f,N=N,H=H,eff=e,err=s))
    R=pd.DataFrame(R); return R
RR=ratio()
if __name__=='__main__':
    print('random in / late window ratio',RR)
    for sm,dm in ((40,150),(40,70),(-40,150)):
        d=load(sm,dm); R=table(d,np.r_[1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,18,20,25,30,40,76.]); L=R[R.lo>=30].groupby('probe')[['N','H']].sum(); L=L.H/L.N; print('late',L.to_dict()); R['rel']=R.eff/R.probe.map(L); R['erel']=R.err/R.probe.map(L); print(sm,dm); print(R.assign(v=[f'{x:.2f}+-{y:.2f}' for x,y in zip(R.rel,R.erel)]).pivot(index=['lo','hi'],columns=['probe','ded'],values='v').to_string());  R.to_csv(f'crossing_{"far" if sm>0 else "near"}{dm}.csv',index=False)
