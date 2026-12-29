"""toy.py -- own photon transport by hand: evaluated lines (ENSDF/CapGam) from the capture points of a part to the 8 bars, Klein-Nishina + pair, electron path in the 2 cm bar -> toy.csv"""
import numpy as np,pandas as pd,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/xs/cap'); import spectra as SPC
rng=np.random.default_rng(3); o=pd.read_parquet('prompt_nph.parquet'); V={}
import glob
v=pd.concat([pd.read_csv(f)[['vol','name']].drop_duplicates() for f in glob.glob('/media/ucla/work/ntof_pass2/holistic3/room/eos/nplate/nph_*_00[0-9]_tally.csv.gz')]).drop_duplicates('vol').set_index('vol').name
o['name']=o.vol.map(v); b=o[o.name.isin(['BackScintL','BackScintR'])&(o.kind==1)]; BX=[]
for a in range(4):
    for nm in('BackScintL','BackScintR'): q=b[(b.arm==a)&(b.name==nm)]; q=q[(np.abs(q[['x','y','z']]-q[['x','y','z']].median())<190).all(axis=1)]; BX.append((q[['x','y','z']].quantile(.004).to_numpy(),q[['x','y','z']].quantile(.996).to_numpy()))
for l,h in BX: print(l.round(),h.round())
me=.511; NE=3.37e23*1.032/1.0*1.0   # electrons per cm3 in PVT (3.37e23/g x 1.032)
def kn(E,n):
    T=np.empty(n); left=np.arange(n)
    while len(left):
        e=E[left]; k=e/me; tm=e*2*k/(1+2*k); t=rng.random(len(e))*tm; r=(e-t)/e; c=1-me*(1/(e-t)-1/e); m_=rng.random(len(e))*((1+2*k)+1/(1+2*k))<(r+1/r-1+c*c); T[left[m_]]=t[m_]; left=left[~m_]
    return T
def skn(E): k=E/me; return 2*np.pi*(2.818e-13)**2*((1+k)/k**2*(2*(1+k)/(1+2*k)-np.log(1+2*k)/k)+np.log(1+2*k)/(2*k)-(1+3*k)/(1+2*k)**2)
def pair(E): return np.interp(E,[1.02,1.5,2,3,4,5,6,8,10],np.array([0,.00005,.0004,.0012,.0020,.0027,.0033,.0043,.0052])*1.032)  # cm^-1, CH (XCOM carbon scaled, from memory)
def run(P,El,Iw,n=2500000,g=3.,ext=0.):
    ph=Iw.sum(); E=rng.choice(El,n,p=Iw/ph); p=P[rng.integers(len(P),size=n)]; c=rng.uniform(-1,1,n); f=rng.uniform(0,2*np.pi,n); s=np.sqrt(1-c*c); d=np.c_[s*np.cos(f),c,s*np.sin(f)]; dep=[]
    for l0,h0 in BX:
        k_=int(np.argmin(h0-l0)); l,h=l0.copy(),h0.copy(); l[k_]-=ext*10; h[k_]+=ext*10
        with np.errstate(divide='ignore',invalid='ignore'): t1=(l-p)/d; t2=(h-p)/d
        a=np.maximum(np.minimum(t1,t2).max(1),0); z=np.maximum(t1,t2).min(1); m=z>a; L=(z[m]-a[m])/10; e=E[m]; mc=skn(e)*NE; mp=pair(e); mu=mc+mp; w=(1-np.exp(-mu*L))*np.exp(-mu/1.032*g); isp=rng.random(m.sum())<mp/mu; T=kn(e,m.sum()); T=np.where(isp,e-1.022,T)
        # electron: starts at uniform depth, direction from Compton kinematics (pair: forward), range R=T/2.0 cm (CSDA ~ 1.95 MeV/cm above 1 MeV)
        x=p[m]+d[m]*(a[m]+rng.random(m.sum())*(z[m]-a[m]))[:,None]; ct=np.where(isp,.98,(1+e/me)*np.sqrt(np.maximum(T/(T+2*me),0))/(e/me)).clip(0,1); u=rng.normal(size=(m.sum(),3)); u-=(u*d[m]).sum(1)[:,None]*d[m]; u/=np.linalg.norm(u,axis=1)[:,None]; q=ct[:,None]*d[m]+np.sqrt(1-ct**2)[:,None]*u
        with np.errstate(divide='ignore',invalid='ignore'): s1=(l0-x)/q; s2=(h0-x)/q
        ta=np.maximum(np.minimum(s1,s2).max(1),0)/10; tb=np.maximum(s1,s2).min(1)/10; R=.8*T/2.0; D=T*np.maximum(np.minimum(tb,R)-ta,0)/np.maximum(R,1e-6); dep.append(np.c_[D,w])
    D=np.concatenate(dep); f_=lambda a,b:D[(D[:,0]>a)&(D[:,0]<b),1].sum()/n*ph; return f_(1,99),f_(3,7)
def lines(z):
    sy=SPC.SY[z]; h=0; S=0
    for a,ab,sg,Q in SPC.ISO[z]:
        r=SPC.capgam_iso(sy.upper(),a) or SPC.capgam_iso(sy,a)
        if r: h=h+r[0]*ab*sg; S+=ab*sg
    return SPC.mid,h/S
XT=float(sys.argv[1]); R=[]; e,w=lines(13); dec=pd.read_parquet('dec_nph.parquet'); dec=dec[(dec.A==28)&dec.Z.isin([13,14])]; dec['name']=dec.vol.map(v); T=pd.read_parquet('tal_nph.parquet'); C1=pd.read_csv('cap1_vol.csv'); print('Al photons >3 MeV per capture (ENSDF)',w[e>3].sum().round(3),'all',w.sum().round(2),'sum E',(w*e).sum().round(2))
for nm in('GasFrame_Al','He3Cap_Al','SupportPlate_Al','WindowFlange_Al','Mech_post_216','pf_window_flange'):
    q=o[(o.name==nm)&(o.kind==1)&(o.Z==13)]; pr=q; far=q; P=q[['x','y','z']].to_numpy()  # points biased towards seen captures: weight out by reflecting over the four arms
    if nm in('GasFrame_Al','SupportPlate_Al','WindowFlange_Al'): P=np.concatenate([P@np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]) for a in(0,)])
    a28=run(P,np.array([1.779]),np.array([1.]),ext=XT); ap=run(P,e,w,ext=XT); t=T[(T.name==nm)]; n28=t[(t.kind==4)&(t.Z==13)&(t.A==28)].nw.sum(); d=dec[dec.name==nm]; g28=(((d.p0>1).astype(int)+(d.p1>1))*d.w).sum()/n28; c=C1[(C1.name==nm)&(C1.Z==13)&(C1.target=='3He')]; R.append(dict(part=nm,toy28=a28[0],g4_28=g28,toy_hard=ap[1],g4_hard=float(c.hard.sum()/c.nw.sum()),captures=float(c.nw.sum())))
R=pd.DataFrame(R); R['r28']=R.toy28/R.g4_28; R['rh']=R.toy_hard/R.g4_hard; R.to_csv('toy_%g.csv'%XT,index=False); print(R.round(5).to_string())
hb=T[(T.kind==1)&(T.Z==1)&T.name.isin(['BackScintL','BackScintR'])&(T.tb>=25)&(T.tb<=35)]; nH=8*20*30*2*1.032*6.022e23/13.05*1.104; print('fluence from H captures in the bars, 1-20 ms: %.1f n/cm2 (1/v)'%((hb.nw*np.where(hb.tb==35,.45,1)).sum()/(nH*.3326e-24)))
