"""is the 10.8 / 7.9 mrad of refpoint real? same events (ej.parquet), gas term taken (1) as uniform chord s68, (2) convolved with muon residuals, (3) with the fit's own depth weights"""
import numpy as np,pandas as pd,re
W='/media/ucla/work/ntof_pass2/'; H=W+'holistic8/refpoint/'; s68=lambda x:np.quantile(abs(x-np.median(x)),.68)
j=pd.read_parquet(H+'ej.parquet').reset_index(drop=True); print(len(j),j.ke.describe().round(2).to_dict())
r68=lambda x:s68(x[abs(x)<100])
g=np.array([-9.2,-12.6,-13.2,-11.3,-7.7,-3.5,.5,4.2,7.1,9.3,10.3,10.3,9.1,6.9])/1e3
gas=pd.read_parquet(H+'gas.parquet'); s=pd.read_parquet(W+'g4lib2/b12_digi/steps.parquet'); k=['file','eventID','trackID','armID']; print(s.groupby(k).size().describe().round(1).to_dict()); print('w range',s.w.quantile([0,.01,.5,.99,1]).tolist(), 'entry w0',gas.w0.median())
gas['kl']=(gas.wlo*1000).round(); gas['kh']=(gas.whi*1000).round(); gg=gas.drop_duplicates(['kl','kh','su'])
j=j.merge(gg[['kl','kh','su']+k],on=['kl','kh','su'],suffixes=('','_g')); kk=[c if c in('trackID',) else c for c in k]
kc=['file_g','eventID_g','trackID','armID'] if 'file_g' in j else k; kc=[c if c in j else c.replace('_g','') for c in kc]; print(kc,len(j))
st=s.merge(j[kc].drop_duplicates().rename(columns=dict(zip(kc,k))).astype(s[k].dtypes.to_dict()),on=k); L=st.groupby(k).w.transform('min'); Hh=st.groupby(k).w.transform('max')
for flip in (0,1):
    d=((st.w-L)/(Hh-L)); d=1-d if flip else d; st['b']=np.clip((d*14).astype(int),0,13); a=st.groupby(k+['b']).agg(u=('u','mean')).u.unstack('b'); a=a.interpolate(axis=1,limit_direction='both'); 
    sl=(a.to_numpy()*g).sum(1); wd=(Hh-L).groupby([st[c] for c in k]).first().reindex(a.index).to_numpy(); sl=sl*30.2/wd*(1 if not flip else -1); a[f'sd']=sl
    key=pd.MultiIndex.from_frame(j[kc].set_axis(k,axis=1).astype(s[k].dtypes.to_dict())); j[f'sd{flip}']=a['sd'].reindex(key).to_numpy(); q=1e3*(j[f'sd{flip}']-j.fu); print('flip',flip,'median det-chord %.1f s68 %.1f mrad; corr with chord error %.2f'%(q.median(),s68(q.dropna()),np.corrcoef(np.clip(q.fillna(0),-20,20),np.clip(j.ch,-60,60))[0,1]))
rng=np.random.default_rng(0)
for A in 'AC':
    m=pd.read_parquet(W+f'g4_sim/muons_{A}_pass2.parquet'); m=m[m.x_ok&m.x_quality_ok&(m.tan_u.abs()<.5)&(m.tan_v.abs()<.5)]; sg=np.sign(np.corrcoef(m.x_tan_theta,m.tan_u)[0,1]); r=1e3*(sg*m.x_tan_theta-m.tan_u); r=r[r.abs()<100].to_numpy()
    q=j[j.arm_==A]; M=r68(r); En=r68(q.en); Ga=r68(q.ga); ex=lambda v:np.sign(v)*abs(v)**.5
    print(A,len(q),'mu %.1f chord err %.1f gas %.1f entry err %.1f -> excess (their way) %.1f'%(M,r68(q.ch),Ga,En,ex(En**2-M**2-Ga**2)))
    for n,x in(('muon residual drawn + uniform-chord gas',q.ga),('muon residual + gas with fit weights, w up',1e3*(q.sd0-q.su)),('muon residual + gas with fit weights, w down',1e3*(q.sd1-q.su))):
        x=x.dropna().to_numpy(); e=[r68(np.repeat(x,5)+rng.choice(r,5*len(x))) for _ in range(20)]; b=[r68(rng.choice(q.en.to_numpy(),len(q)))**2 for _ in range(200)]; v=En**2-np.mean(e)**2; print('   %-45s expected %.1f, seen %.1f, excess %.1f mrad (var %.0f +- %.0f)'%(n,np.mean(e),En,ex(v),v,np.std(b)))
