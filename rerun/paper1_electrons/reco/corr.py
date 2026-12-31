"""corr.py -- where the extra electron error comes from: regress (reco - line) on (line - entry), (exit - entry) and test a depth-weighted path line"""
import sys,os,numpy as np,pandas as pd
W='/media/ucla/work/claude-jobs/08e670c7/electrons_reco/'; A=lambda t:np.degrees(np.arctan(t)); s68=lambda a:np.percentile(abs(a-np.median(a)),68); v=sys.argv[1] if len(sys.argv)>1 else 'nom'
for th in (0,12):
  for E in (3,4,6,8,12,16):
    f=f'{W}out/electron_{E}_{th}_{v}.parquet'
    if not os.path.exists(f): continue
    r=pd.read_parquet(f); s=pd.read_parquet(f'{W}steps/electron_{E}_{th}_steps.parquet'); s=s[s.ev.isin(r['ev'])]
    out=[]
    for p in 'xy':
        def wl(q,w):
            q=q.assign(w=w); g=q.groupby('ev'); 
            S,Sd,Sx,Sdd,Sdx=[z.groupby(q.ev).sum() for z in (q.w,q.w*q.d,q.w*q[p],q.w*q.d**2,q.w*q.d*q[p])]; return (S*Sdx-Sd*Sx)/(S*Sdd-Sd**2)
        pr=s[s.prim]; wd=1/(.3**2+.023**2*pr.d/.0358)
        L=r[f'{p}_tan_theta'].to_numpy(float); k=np.isfinite(L); d=pd.DataFrame(dict(reco=A(L),lin=A(r['lin_'+p]),ent=A(r['ent_'+p]),exi=A(r['exi_'+p]),
          clu=A(wl(pr,pr.n).reindex(r['ev']).to_numpy()),dif=A(wl(pr,pr.n*wd).reindex(r['ev']).to_numpy()),flat=A(wl(pr,wd).reindex(r['ev']).to_numpy())))[k]; out.append(d)
    d=pd.concat(out); a,b=d.reco-d.lin,d.lin-d.ent; m=(abs(a)<2)&(abs(b)<4*s68(b)); print(E,th,'s68 reco-lin %.3f | reco-chargeline %.3f reco-diffusion&charge line %.3f | truth: chargeline-lin %.3f diffline-lin %.3f'%(s68(a),s68(d.reco-d.clu),s68(d.reco-d.dif),s68(d.clu-d.lin),s68(d.dif-d.lin)),'| slope a on b %.3f+-%.3f'%(np.polyfit(b[m],a[m],1)[0],np.std(a[m])/np.std(b[m])/m.sum()**.5),'| s68 reco-ent %.3f lin-ent %.3f dif-ent %.3f'%(s68(d.reco-d.ent),s68(b),s68(d.dif-d.ent)))
