import pandas as pd,numpy as np
T=pd.read_csv('templ.csv'); T['subrun']=T.subrun.astype(str); lead=pd.Timestamp('2026-08-04 06:45').timestamp(); r=T[T.run==128]; L=[]
for a in 'ABCD':
    s=pd.read_csv(f'sub_{a}.csv').merge(T[T.det==a].drop(columns=['det','run']).assign(rn=T.run),on=['rn','subrun']); x=np.log(s.qt/s.q_per_1e12p_nc); z=lambda y:np.sqrt(np.mean((y.groupby(s.rn).median()-y.groupby(s.rn).median().median())**2))
    y=np.log(s.qt.clip(lower=.1)); yc=y-s.g-s.P; w=1/np.hypot(s.et/s.qt,.03); M=np.c_[np.ones(len(s)),s.g,s.P]; ok=np.isfinite(y)&np.isfinite(s.g)&(s.et/s.qt<.2)
    k=np.ones(len(s))*ok
    for _ in range(8): c=np.linalg.lstsq(M*(w*k**.5).values[:,None],y*w*k**.5,rcond=None)[0]; r=(y-M@c)*w; k=np.minimum(1,1.5/np.maximum(abs(r),1e-9))*ok
    post=s.t_start>lead; near=abs(s.t_start-lead)<4*86400; R=lambda v,m=True:np.exp(np.median(v[ok&post&m])-np.median(v[ok&~post&m]))
    rng=np.random.default_rng(2); ur=s.rn.unique(); bb=[]; 
    for _ in range(300):
        u=np.concatenate([np.where(s.rn==q)[0] for q in rng.choice(ur,len(ur))]); yy,pp,oo=yc.values[u],post.values[u],ok.values[u]; b=np.linalg.lstsq(M[u]*w.values[u][:,None],y.values[u]*w.values[u],rcond=None)[0]; bb.append((np.median(yy[oo&pp])-np.median(yy[oo&~pp]),b[1],b[2]))
    e=np.std(bb,0)
    print(a,len(s),'median new %.2f old %.2f nC/1e12; new/old by rate <.15 %.3f, .15-.25 %.3f, .25-.32 %.3f, >.32 %.3f'%(s.qt.median(),s.q_per_1e12p_nc.median(),*[np.exp(np.median(x[(s.pulse_rate_hz>l)&(s.pulse_rate_hz<=h)])) for l,h in((0,.15),(.15,.25),(.25,.32),(.32,1))]),'| run rms old %.3f new %.3f new corrected %.3f'%(z(np.log(s.q_per_1e12p_nc)),z(y),z(yc)),'| slope gain %.2f+-%.2f P %.2f+-%.2f'%(c[1],e[1],c[2],e[2]),'| lead raw %.3f cor %.3f+-%.3f near %.3f'%(R(y),R(yc),e[0],R(yc,near)),'corr rate %.2f'%np.corrcoef(yc[ok],s.pulse_rate_hz[ok])[0,1])
    q=pd.DataFrame(dict(rn=s.rn,old=np.log(s.q_per_1e12p_nc),new=y,cor=yc)).groupby('rn').median(); q=100*(q-q.median()); q['det']=a; L.append(q)
p=pd.concat(L).reset_index(); p.to_csv('run_charge.csv',index=False); print(p.pivot(index='rn',columns='det',values=['old','new','cor']).loc[[84,96,98,106,120,122,126,128,130,132,135,139,141,143,145,150,160]].drop(columns=[(k,'B') for k in('old','new','cor')]).round(0).to_string())
