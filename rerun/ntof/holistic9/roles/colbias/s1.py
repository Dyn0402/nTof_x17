from cm import *
from c1 import nohole,line
sel={'C edge x 20-26':('C',20,26),'C x 38-50':('C',38,50),'C ref x -40..0':('C',-40,0),'D x 30-35':('D',30,35),'D x -15..-5':('D',-15,-5)}
rows=[]
dat={a:el(a,['q_rel','intensity_e10','drift_len_mm','x_t0_err','x_t0','x_chi2_ex','x_n_flagged'],late=8e6) for a in 'ACD'}
for a,d in dat.items():
    late=d.t_since_flash_ns>25e6; c=np.median(d.u[late&((d.u-np.median(d.u)).abs()<60)]); d['du']=d.u-c; d['ms']=d.t_since_flash_ns/1e6; d['rn']=d.run.astype(str).str[4:].astype(int); d['late']=late
    d['ded']=d.intensity_e10>600 if d.intensity_e10.median()>50 else d.intensity_e10>.6
S={'8-15 ms':lambda d:d.ms<15,'15-25 ms':lambda d:(d.ms>15)&(d.ms<25),'25-40 ms':lambda d:(d.ms>25)&(d.ms<40),'> 40 ms':lambda d:d.ms>40,'dedicated':lambda d:d.late&d.ded,'parasitic':lambda d:d.late&~d.ded,'runs <= 95':lambda d:d.late&(d.rn<=95),'96-120':lambda d:d.late&d.rn.between(96,120),'> 120':lambda d:d.late&(d.rn>120),'low charge third':lambda d:d.late&(d.q_rel<d.q_rel.quantile(.33)),'high charge third':lambda d:d.late&(d.q_rel>d.q_rel.quantile(.67)),'y < -40':lambda d:d.late&(d.y_local<-40),'y > 20':lambda d:d.late&(d.y_local>20)}
O=[]
for n,f in S.items():
    r=[]
    for k,(a,lo,hi) in sel.items():
        d=dat[a]; z=d[f(d)&d.x_local.between(lo,hi)&(d.du.abs()<60)]; r.append('%.1f+-%.1f'%(z.du.median(),1.25*r68(z.du)/len(z)**.5) if len(z)>50 else '-')
    for a in 'ACD':
        d=dat[a]; z=nohole(d[f(d)&(d.du.abs()<60)],a); A,e,_=line(z.x_local.to_numpy(float),z.y_local.to_numpy(float),z.du.to_numpy(float)); r.append('%.2f+-%.2f'%(A[1],e))
    O.append([n]+r)
print(pd.DataFrame(O,columns=['split']+list(sel)+['slope '+a for a in 'ACD']).to_string())
print({a:(d.ded.mean(),d.intensity_e10.describe()[['min','50%','max']].tolist()) for a,d in dat.items()})
