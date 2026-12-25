"""Pointing check on pass-2 tables: which wall group / plastic bar fired against the group / bar the track points at, own-arm late triggers (>=25 ms), single gated tracks.
Also end-to-end asymmetry vs v (top/bottom swap test) per group. -> point_wall.csv point_plas.csv point_v.csv"""
import pandas as pd,numpy as np,glob,json
D=json.load(open('/media/ucla/work/ntof_pass2/ana/scint_stack/ana/meta.json'))['cal']; G=pd.read_csv('/media/ucla/work/ntof_pass2/ana/scint_stack/geometry.csv').drop_duplicates('arm').set_index('arm'); cap=dict(A=(-9.3,-31.3),C=(9.3,-31.3),D=(3.45,-31.3))
E=np.array([-225,-125,-25,75,175.]); cols=['run','arm','n_trk','t_since_flash_ns','u_mm','v_mm','tan_raw_x','tan_v_raw','hw_A','hw_C','hw_D','p1_amp_on','p2_amp_on','p1_dt_on','p2_dt_on']+[f'w{i}_{q}_on' for i in range(1,9) for q in('amp','dt')]
X=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/*.parquet')):
    t=pd.read_parquet(f,columns=cols); t=t[(t.n_trk==1)&(t.t_since_flash_ns>=25e6)&(t.arm!='B')]; t['arm']=t.arm.astype(str); t['run']=t.run.astype(str).str[4:].astype(int); X.append(t)
t=pd.concat(X,ignore_index=True)
out=[];pl=[];vv=[];st=[]
for a in 'ACD':
    d=t[(t.arm==a)&t['hw_'+a]].copy(); c=D[a]; g=G.loc[a]; ax=(d.u_mm-cap[a][0])/g.w_strip
    uw=d.u_mm+g.L_wall*(c['alpha']*ax+c['lam']*d.tan_raw_x)-c['off_w']; up=d.u_mm+g.L_plas*(c['alpha']*ax+c['lam']*d.tan_raw_x)-c['off_p']; vw=d.v_mm+g.L_wall*c['lam_v']*d.tan_v_raw
    S=np.stack([d[f'w{2*i+1}_amp_on'].fillna(0)+d[f'w{2*i+2}_amp_on'].fillna(0) for i in range(4)],1); fg=S.argmax(1); pg=np.digitize(uw,E)-1; edge=np.abs(uw.to_numpy()[:,None]-E[None]).min(1)
    k=(edge>30)&(pg>=0)&(pg<4)
    M=pd.crosstab(pg[k],fg[k],normalize='index'); print(a,'wall: pointed (row) vs largest fired (col), >30 mm from a boundary, n=',k.sum()); print(M.round(4).to_string())
    for i in range(4):
        for j in range(4): out.append(dict(arm=a,pointed=i+1,fired=j+1,frac=M.loc[i,j] if (i in M.index and j in M.columns) else 0,n=int((pg[k]==i).sum())))
    P=d[['p1_amp_on','p2_amp_on']].fillna(0).to_numpy(); fb=P.argmax(1)+1; k=(np.abs(up)>60)&(np.abs(up)<170); M=pd.crosstab(np.where(up[k]>0,'u>0','u<0'),fb[k],normalize='index'); print(M.round(4).to_string(),'plas u',g.plas_u_1,g.plas_u_2); pl.append(M.assign(arm=a))
    # per run stability of the correct-group fraction and of the boundary offset
    kk=(edge>30)&(pg>=0)&(pg<4); r=pd.DataFrame(dict(run=d.run[kk],ok=(pg==fg)[kk])).groupby('run').ok.agg(['mean','size']); st.append(r.assign(arm=a)); print('per-run correct frac',r['mean'].describe().round(4).to_dict())
    for i in range(4):
        a1,a2=d[f'w{2*i+1}_amp_on'].to_numpy(),d[f'w{2*i+2}_amp_on'].to_numpy(); q=(pg==i)&(fg==i)&(edge>15)&np.isfinite(a1)&np.isfinite(a2); lr=np.log(a1/a2)[q]; dt=(d[f'w{2*i+1}_dt_on']-d[f'w{2*i+2}_dt_on']).to_numpy()[q]; v=vw.to_numpy()[q]
        b=[np.median(lr[(v>x)&(v<x+30)]) for x in range(-150,150,30)]; s,c0=np.polyfit(np.arange(-135,165,30),b,1); tb=[np.median(dt[(v>x)&(v<x+30)]) for x in range(-150,150,30)]; s2,c2=np.polyfit(np.arange(-135,165,30),tb,1)
        vv.append(dict(arm=a,group=i+1,n=int(q.sum()),slope_lnratio_per_m=s*1e3,balance_v0=c0,atten_mm=2/abs(s),slope_dt_ns_per_m=s2*1e3,dt0=c2,miss1=float(np.mean(~np.isfinite(a1[(pg==i)&(fg==i)]))),miss2=float(np.mean(~np.isfinite(a2[(pg==i)&(fg==i)])))))
pd.DataFrame(out).to_csv('point_wall.csv',index=False); pd.concat(pl).to_csv('point_plas.csv'); pd.concat(st).to_csv('point_runs.csv'); V=pd.DataFrame(vv); V.to_csv('point_v.csv',index=False); print(V.round(4).to_string())
