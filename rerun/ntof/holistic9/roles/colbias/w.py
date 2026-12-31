"""w.py -- shared: data and simulation of the miss distance of late 12B electrons, and the fit of the missing width"""
import warnings; warnings.filterwarnings('ignore')
from lib import *
import sys,glob; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry'); import scint_cal as sc
ARM={0:'D',2:'A',3:'C'}; TB=[0,.1,.2,.3,.51]
def data(a):
    e=pd.read_parquet('el.parquet',filters=[('arm','==',a),('t_since_flash_ns','>',25e6)]); e['s']=(e.x_local-239.6*e.tanx)/np.sqrt(1+e.tanx**2) if a!='D' else (e.x_local-239.1*e.tanx)/np.sqrt(1+e.tanx**2)
    e['E']=np.nan
    for i,b in(('L',1),('R',2)):
        m=e.pred_plastic==i; e.loc[m,'E']=sc.plastic_MeV(e.plastic_mv_this_arm[m],f'{a}{b}',period='prod')[0]
    return e.dropna(subset=['s','E'])
def sims(files):
    L=[]
    for f in files:
        t=pd.read_parquet(f+'_tracks.parquet'); A=pd.read_parquet(f+'_arms.parquet'); t=t[t.full&(t.particle=='e-')&(t.op=='RadioactiveDecay')&(t.tu.abs()<.7)&(t.tv.abs()<.7)]; t=t.merge(A[['event','arm','pL','pR','g0','g1','g2','g3']],on=['event','arm']); t['f']=f.split('/')[-1]; L.append(t)
    t=pd.concat(L,ignore_index=True); return t[t.arm.isin([0,2,3])]
ej=pd.read_parquet('ej.parquet'); ej=ej[ej.str_=='lone']; mcl=pd.read_parquet('mcl.parquet')
W='/media/ucla/work/ntof_pass2/'
def mudig(A):
    m=pd.read_parquet(W+f'g4_sim/muons_{A}_pass2.parquet'); m=m[m.x_ok&m.x_quality_ok&(m.tan_u.abs()<.5)&(m.tan_v.abs()<.5)]; sg=np.sign(np.corrcoef(m.x_tan_theta,m.tan_u)[0,1]); r=1e3*(sg*m.x_tan_theta-m.tan_u); return m.tan_u.abs(),r
SM={}; SD={}
for A in 'AC':
    q=mcl[mcl.arm==A]; tu,r=mudig(A); SM[A]=np.array([gfit(q.r[(q.tx.abs()>=TB[i])&(q.tx.abs()<TB[i+1])],80)[1] for i in range(4)]); SM[A+'68']=np.array([r68(q.r[(q.tx.abs()>=TB[i])&(q.tx.abs()<TB[i+1])]) for i in range(4)]); SD[A]=np.array([r68(r[(tu>=TB[i])&(tu<TB[i+1])&(r.abs()<60)]) for i in range(4)])
SM['D']=np.sqrt((SM['A']**2+SM['C']**2)/2); SM['D68']=np.sqrt((SM['A68']**2+SM['C68']**2)/2); SD['D']=np.sqrt((SD['A']**2+SD['C']**2)/2)
def model(t,a,mode,rng,rep=4,sc68=False,muscale=1.):
    """adds the error of the measurement. mode: 'true' (entry direction), 'gas', 'point' (muon error of data + gas chord, as pointing), 'full' (digitised electrons + muon data-digitised)"""
    code={v:k for k,v in ARM.items()}[a]; q=t[t.arm==code]; q=pd.concat([q]*rep,ignore_index=True); D=239.6 if a!='D' else 239.1
    w0=D-35.1; T=q.ke.to_numpy(float); pb=((T+.511)**2-.511**2)/(T+.511); tu=q.tu.to_numpy(float); i=np.digitize(abs(tu),TB[1:-1]); m=q.u.to_numpy(float)-tu*(q.w.to_numpy(float)+w0); z=rng.normal(size=len(q)); mu=(SM[a+'68'] if sc68 else SM[a])[i]*muscale
    if mode in('gas','point'): m=m+17.3/pb*rng.normal(size=len(q))
    if mode=='point': m=m-.2251*mu*z
    if mode=='full':
        src=ej[ej.arm_==a] if a!='D' else ej; add=np.zeros(len(q)); 
        for k in range(4):
            p=src[(src.tan_u.abs()>=TB[k])&(src.tan_u.abs()<TB[k+1])&(src.mr.abs()<60)].sort_values('ke'); w=np.where(i==k)[0]; med=p.mr.median(); r=(np.searchsorted(p.ke.to_numpy(),T[w])+rng.integers(-40,41,len(w))).clip(0,len(p)-1); add[w]=p.mr.to_numpy()[r]-med
        ex=np.sqrt(np.maximum(mu**2-SD[a][i]**2,0)); m=m+add-.2251*ex*z+np.where(pb<4.3,np.sqrt(np.maximum((17.3/pb)**2-(17.3/4.8)**2,0)),0)*rng.normal(size=len(q))
    q['tx']=tu; q['x']=q.u+tu*(35.1-q.w); q['y']=q.v+q.tv*(35.1-q.w); q['s']=m/np.sqrt(1+tu**2)
    ok,p,_=sc.triggers(q[['pL','pR']].to_numpy(),q[['g0','g1','g2','g3']].to_numpy(),a,rng,period='prod'); q['trg']=ok&(abs(tu)<.5)&(q.tv.abs()<.5)
    b=np.where(p[:,0]>=p[:,1],1,2); q['E']=np.where(b==1,sc.plastic_MeV(p[:,0],f'{a}1',period='prod')[0],sc.plastic_MeV(p[:,1],f'{a}2',period='prod')[0]); return q[q.trg]
def cut(d,a,area,sim=False):
    x,y=(d.x,d.y) if sim else (d.x_local,d.y_local)
    if area=='all': return d
    if area=='clean':  # as in pointing's FINDINGS
        k=(x.abs()<95)&(y>-125)&(y<60)
        if a=='C': k&=~((x>0)&(x<50))
        if a=='D': k&=~((x>-5)&(x<60))
        return d[k]
    if area=='live':    # no choice by width: no censored strip in the fit, y where the angle gate does not cut capsule tracks
        k=(y>-125)&(y<60)
        if not sim: k&=(d.x_cens_frac.fillna(0)==0)&(d.x_n_flagged.fillna(0)==0)
        return d[k]
    if area=='yonly': return d[(y>-125)&(y<60)]
H=90
def rest(ds,ss,w=None,smax=16.):
    """binned fit: sim (x) Gauss(sig), shifted, + flat -> sig, background, chi2; ds, ss = arrays about their medians"""
    from scipy.special import erf
    B=np.arange(-H,H+1e-6,2.); n,_=np.histogram(ds,B); hb=np.arange(-H-60,H+60.1,1.); hs,_=np.histogram(ss,hb,weights=w); hc=hb[:-1]+.5; hs=hs/hs.sum(); neff=(hs>0).sum()
    def pdf(p):
        sg=max(abs(p[0]),.05); f=1/(1+np.exp(-p[2])); cd=.5*(1+erf((B[:,None]-hc[None,:]-p[1])/sg/2**.5)); m=np.diff(cd@hs,axis=0) if False else np.diff(cd@hs); return (1-f)*m/m.sum()+f/len(m)
    g=lambda p: -(n*np.log(np.maximum(pdf(p),1e-12))).sum()
    best=min((minimize(g,[s0,0,-3.5],method='Nelder-Mead',options=dict(xatol=1e-3,fatol=.05,maxiter=600)) for s0 in(2.,7.)),key=lambda r:r.fun); return min(abs(best.x[0]),99),1/(1+np.exp(-best.x[2])),best.x[1]
def cen(s): m=np.median(s[abs(s-np.median(s))<60]); return s-m
