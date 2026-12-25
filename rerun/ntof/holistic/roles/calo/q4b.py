"""Final Q4: capture component at 3-5, 5-8, 8-12, 12-20 ms (accidentals = shifted wall window, 12B from 40-76 ms, cosmics all removed) against every simulated source, same cuts.
Late component (40-76 ms, cosmics removed) as capsule 12B + counter-born 12B: fit of the counter share on wall tail and >= 2 groups."""
from topo import *; from q2a import cal,cosm
S=[]; NB=0
for F in sorted(glob.glob('trg3/*_224???.parquet')):
    if int(F[-14:-8])<224582: continue
    d=cal(pd.read_parquet(F)); S.append(d[d.hw&(d.P>=3.3)&(d.Wm>=.32)]); NB+=len(pd.read_parquet(F.replace('.parquet','_b.parquet')))
S=pd.concat(S); c,Tc=cosm(); TAU=29.14; pe=np.r_[3.3,4.1,4.9,5.7,6.5,7.3,8.2,10]
def ob(d,w=None):
    return np.r_[len(d),(d.Wm>.76).sum(),(d.Wm>1.13).sum(),(d.ng>=2).sum(),np.histogram(d.P,pe)[0]].astype(float)
def fr(v,e): return np.r_[v[1:4]/v[0],v[4:]/v[0]],np.sqrt(e[1:]**2)/v[0]
rows=[]
for a in range(4):
    x=S[S.arm==a]; r,ac=x[x.ctl==0],x[x.ctl==1]; k=ob(c[c.arm==a])/Tc*NB; L=ob(r[r.t.between(40,76)]); l=L-k*36; g=np.exp(-40/TAU)-np.exp(-76/TAU); v,e=fr(l,np.sqrt(L)); rows.append((ARM[a],'late 40-76',l[0],*v,*e))
    for t0,t1 in((3,5),(5,8),(8,12),(12,20)):
        A=ob(r[r.t.between(t0,t1)]); B=ob(ac[ac.t.between(t0,t1)]); f=(np.exp(-t0/TAU)-np.exp(-t1/TAU))/g; v=A-B-k*(t1-t0)-l*f; e=np.sqrt(A+B+L*f*f); q,qe=fr(v,e); rows.append((ARM[a],f'cap {t0}-{t1}',v[0],*q,*qe))
for t in('b12m','spl','sls','swl','lib','capm','gtb','gsd'):
    d,n=simE(t); h=d[d.hw&(d.P>=3.3)&(d.Wm>=.32)]; sets=[(t,h)]
    if t=='lib': sets+=[('lib capsule',h[h.capture_vol.astype(str).str.contains('apsule|Wrap|Liner|CFRP|Al')]),('lib other',h[~h.capture_vol.astype(str).str.contains('apsule|Wrap|Liner|CFRP|Al')])]; print(h.capture_vol.value_counts().head(12))
    for nm,z in sets:
        v=ob(z); q,qe=fr(v,np.sqrt(v)); rows.append(('G4',nm,v[0],*q,*qe))
R=pd.DataFrame(rows,columns=['arm','set','n']+['w>.76','w>1.13','ng2']+[f'P{x}' for x in pe[:-1]]+['e_w','e_w1','e_ng2']+[f'e{x}' for x in pe[:-1]]); R.to_csv('q4b.csv',index=False); print(R.iloc[:,:13].round(4).to_string()); print(R[['arm','set','e_w','e_w1','e_ng2','e3.3','e6.5','e8.2']].round(4).to_string())
