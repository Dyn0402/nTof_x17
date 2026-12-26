"""flags.py KEY -- test (1): own bunch join, own trigger clock, own coincidence flags from the raw pulses; compared with triggers/ and with the per-track flags of stage3_r4 -> res1/<key>.json, res1/<key>.parquet"""
from cm import *; import numpy as np,pandas as pd,json
key=sys.argv[1]; os.makedirs('res1',exist_ok=True); pick=pd.read_csv('pick.csv').set_index('key').loc[key]; run,sub=key[:key.index('_',4)],key[key.index('_',4)+1:]; O=dict(key=key)
F=json.load(open(REPO+'/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; MV=np.zeros((12,9))
for i,t in enumerate([a+b for a in('WAL','PSS','LIQ') for b in 'ABCD']):
    for k,v in F.get(t,{}).items(): MV[i,int(k)]=v
# --- DREAM side: bursts from the raw stamps (10 ns units), 0.5 s gap
D=pd.read_parquet(f'raw/{key}.dream.parquet'); D0=D; fe=D.feu.unique(); u=D[D.duplicated(['tag','eventId'],keep=False)]
O['two_feu_same_stamp']=float((u.groupby(['tag','eventId']).ts.nunique()==1).mean()) if len(u) else None
D=D.sort_values(['ts','eventId']).drop_duplicates('eventId').reset_index(drop=True); O['n_raw_events']=len(D); O['duplicate_ids']=int(len(D0)-len(u)//2-len(D)) 
t=D.ts.to_numpy()*10; b=np.cumsum(np.r_[0,np.diff(t)>5e8]); D['bst']=b; D['tb']=t-pd.Series(t).groupby(b).transform('first').to_numpy()
T=pd.read_parquet(TR+f'triggers_{key}.parquet'); M=D.merge(T,left_on='eventId',right_on='event_id',how='outer',indicator=True,suffixes=('_r','')); O['trigger_list']=dict(raw_only=int((M._merge=='left_only').sum()),list_only=int((M._merge=='right_only').sum()),both=int((M._merge=='both').sum()),time_in_burst_differs=int(((M.tb-M.t_burst_ns).abs()>5).sum()))
# --- n_TOF side: large-pulse singles-free pattern: wall and plastic of one arm within 40 ns, both above 0.6 edge
P=pd.read_parquet(f'raw/{key}.psa.parquet'); P['mv']=P.amp*MV[P.det.to_numpy(),P.detn.to_numpy()]; P['ch']=P.det*8+P.detn-1
tf=P.groupby(['BunchNumber','ch']).tflash.first().unstack(); ref=tf.sub(tf.median()).median(axis=1); P=P.assign(tt=P.tof.to_numpy(float)-tf.median().reindex(P.ch).to_numpy()-ref.reindex(P.BunchNumber).to_numpy())   # one flash time per bunch, own latency per channel
P=P.sort_values(['BunchNumber','tt']); WE=np.array([26.,35,38,37]); PE=np.array([112.,136,151,130])
BN=np.sort(P.BunchNumber.unique()); start=np.searchsorted(P.BunchNumber.to_numpy(),BN); stop=np.r_[start[1:],len(P)]; A={}
tt,det,ch,mv=(P[c].to_numpy() for c in('tt','det','ch','mv'))
def coinc(s,e,thr=.85):
    """times and arms of wall-plastic pairs in one bunch"""
    x=[];y=[]
    for a in range(4):
        w=tt[s:e][(det[s:e]==a)&(mv[s:e]>thr*WE[a]/2)]; p=tt[s:e][(det[s:e]==4+a)&(mv[s:e]>thr*PE[a])]
        if len(w) and len(p): i=np.searchsorted(w,p-60); j=np.searchsorted(w,p+60); k=j>i; x.append(p[k]); y.append(np.full(k.sum(),a))
    x=np.concatenate(x); y=np.concatenate(y); o=np.argsort(x); return x[o],y[o]
C={n:coinc(s,e) for n,s,e in zip(BN,start,stop)}
Q=M[(M._merge=='both')&M.bunch.notna()&(M.ntof_run==pick.ntof_run)]; Q=Q[Q.bunch.isin(BN)]
# --- bunch join: fraction of late triggers (5-76 ms) with a coincidence, best common offset within +-3 us, for bunch n+shift; the DREAM/n_TOF clock ratio is fitted on the first bunches
def match(td,c,K,wide):
    p=td*K; i=np.searchsorted(c,p-wide); j=np.searchsorted(c,p+wide); d=np.concatenate([c[a:z]-q for a,z,q in zip(i,j,p)] or [np.zeros(0)]); 
    if not len(d): return 0.,0.
    h,e=np.histogram(d,np.arange(-wide,wide+41,40)); m=e[h.argmax()]+20; k=d[abs(d-m)<80]; m=np.median(k) if len(k) else m; i=np.searchsorted(c,p+m-60); j=np.searchsorted(c,p+m+60); return (j>i).mean(),m
# clock ratio
g={n:q.tb.to_numpy(float)[(q.tb>2e6)] for n,q in Q.groupby('bunch')}; g={n:v for n,v in g.items() if len(v)>=10}
Ks=np.arange(0.9998,1.0002,2e-6); few=list(g)[::max(len(g)//6,1)][:6]
def score(K): return sum(match(g[n],C[n][0],K,3000)[0]*len(g[n]) for n in few)
S=np.array([score(k) for k in Ks]); K=Ks[S.argmax()]; f2=np.arange(K-3e-6,K+3e-6,2e-7); K=f2[np.argmax([score(k) for k in f2])]; O['clock_ratio_minus_1']=K-1
R=[]
for n in g:
    r=dict(bunch=int(n),n=len(g[n]))
    for sh in range(-3,4):
        if n+sh in C: r[f's{sh}'],r[f'o{sh}']=match(g[n],C[n+sh][0],K,20000)
    R.append(r)
R=pd.DataFrame(R); o0=R.o0.median(); O['join']=dict(bunches=len(R),own_median=float(R.s0.median()),own_min=float(R.s0.min()),neighbour_median=float(R[[c for c in R if c[0]=='s' and c!='s0']].stack().median()),neighbour_max=float(R[[c for c in R if c[0]=='s' and c!='s0']].max().max()),best_is_own=int((R.s0>=R[[c for c in R if c[0]=='s']].max(axis=1)).sum()),offset_spread_ns=float(1.4826*(R.o0-o0).abs().median()),offset_out=int(((R.o0-o0).abs()>300).sum()))
R.to_csv(f'res1/{key}.join.csv',index=False)
# time since flash of the list against my own: t_ntof_true = tb*K + offset
O['t_since_flash_minus_mine_us']=[float(x) for x in ((Q.t_since_flash_ns-Q.tb)/1e3).quantile([0,.5,1])]
# --- flags.  bunch offset + K from the coincidences; arm latency = median of the plastic time against the trigger, per arm; then the trigger arm sets the clock
off=R.set_index('bunch').o0; q=Q[~Q.is_flash&Q.bunch.isin(off.index)].reset_index(drop=True); tp=q.tb.to_numpy(float)*K+off.reindex(q.bunch).to_numpy(); s=start[np.searchsorted(BN,q.bunch.astype(int))]; e=stop[np.searchsorted(BN,q.bunch.astype(int))]
ev=[];ii=[]
for k in range(len(q)): a=s[k]+np.searchsorted(tt[s[k]:e[k]],tp[k]-150); z=s[k]+np.searchsorted(tt[s[k]:e[k]],tp[k]+150); ev.append(np.full(z-a,k)); ii.append(np.arange(a,z))
ev=np.concatenate(ev); ii=np.concatenate(ii); H=pd.DataFrame(dict(ev=ev,det=det[ii],ch=ch[ii],mv=mv[ii],dt=tt[ii]-tp[ev])); lat=np.zeros(96)
# refine the clock ratio: slope of the residual against time (robust), plastics
big=(H.det>=4)&(H.det<8)&(H.mv>90); T0=q.tb.to_numpy(float); H['dt0']=H.dt
for it in range(4):
    x=T0[H.ev[big]]; w=H.dt[big].to_numpy(); c=H.ch[big].to_numpy(); w=w-pd.Series(w).groupby(c).transform('median').to_numpy(); k=np.abs(w)<(60 if it<2 else 20); a,b0=np.polyfit(x[k],w[k],1); H['dt']-=a*T0[H.ev]; K+=a
O['clock_ratio_minus_1']=K-1
for _ in range(3):
    big=((H.det<4)&(H.mv>15))|((H.det>=4)&(H.det<8)&(H.mv>90))|(H.det>=8); y=H.dt-lat[H.ch]
    for c in H.ch.unique():
        v=y[big&(H.ch==c)&(y.abs()<60)]
        if len(v)>30: h,x=np.histogram(v,np.arange(-60,61,3)); m=x[h.argmax()]+1.5; lat[c]+=np.median(v[abs(v-m)<15])
    y=(H.dt-lat[H.ch]).to_numpy(); hb=q.bunch.astype(int).to_numpy()[H.ev]; hx=T0[H.ev]/1e7; k=(big&(H.det<8)&(np.abs(y)<60)).to_numpy(); corr=np.zeros(len(H)); BS=[]
    for u in np.unique(hb):     # own straight line per bunch: the ratio of the two clocks differs by ~1e-6 from bunch to bunch
        i=np.flatnonzero(hb==u); j=i[k[i]]; 
        if len(j)<12: continue
        g=np.linspace(-15,15,121); sc=[np.minimum(np.abs(y[j]-x*hx[j]-np.median((y[j]-x*hx[j])[hx[j]<np.median(hx[j])])),15).sum() for x in g]; a=g[int(np.argmin(sc))]; c=np.median((y[j]-a*hx[j])[hx[j]<=np.median(hx[j])])
        for r_ in (12,10,8): r=y[j]-a*hx[j]-c; m=np.abs(r)<r_; a,c=np.polyfit(hx[j][m],y[j][m],1) if m.sum()>=8 else (a,c)
        corr[i]=a*hx[i]+c; BS.append(a*1e-7)
    H['dt']-=corr; O.setdefault('bunch_ratio_sd',[]).append(float(np.std(BS)))
arm_l=np.array([np.median([lat[c] for c in range(a*8,a*8+8) if lat[c]!=0] or [0]) for a in range(4)]); O['arm_latency']=(arm_l-arm_l[3]).round(2).tolist(); H['y']=H.dt-lat[H.ch]; O['residual_ns']=float(1.4826*(H.y[(H.det.between(4,7))&(H.mv>90)&(H.y.abs()<20)]).abs().median())
n=len(q); W=np.zeros((n,4));PP=np.zeros((n,4));TW=np.full((n,4),np.nan);TP=np.full((n,4),np.nan); h=H[H.y.abs()<20]
w=h[h.det<4].copy(); w['g']=w.det*4+(w.ch%8)//2; one=w.sort_values('mv').drop_duplicates(['ev','ch'],keep='last'); G=one.assign(ty=one.mv*one.y).groupby(['ev','g']).agg(m=('mv','sum'),ty=('ty','sum')).reset_index(); G['a']=G.g//4; G=G.sort_values('m').drop_duplicates(['ev','a'],keep='last'); W[G.ev,G.a]=G.m; TW[G.ev,G.a]=G.ty/G.m
p=h[(h.det>=4)&(h.det<8)].sort_values('mv').drop_duplicates(['ev','det'],keep='last'); PP[p.ev,p.det-4]=p.mv; TP[p.ev,p.det-4]=p.y
with np.errstate(invalid='ignore'): tr=(W>.85*WE)&(PP>.85*PE)&(np.abs(TP-TW)<6)
ta=np.where(tr.any(1),np.where(tr,np.nan_to_num(np.abs(TW),nan=99),99).argmin(1),-1)
z=H.y.to_numpy()+np.where(ta[H.ev]>=0,arm_l[H.det%4]-arm_l[np.maximum(ta[H.ev],0)]-np.nan_to_num(TW[H.ev,np.maximum(ta[H.ev],0)]),0)
out=pd.DataFrame(dict(event_id=q.event_id,bunch=q.bunch.astype(int),ms=q.t_since_flash_ns/1e6,has_flags=q.has_flags,no_mm=q.no_mm_hit,my_arm=ta,trig_arm=q.trig_arm)); near=np.abs(z)<=25; edge=np.abs(np.abs(z)-25)<3; cmp=[]
for i,a in enumerate('ABCD'):
    for fam,k in(('wall',0),('plastic',4),('liq',8)):
        f=np.zeros(n,bool); f[H.ev[near&(H.det==k+i)]]=True; g=np.zeros(n,bool); g[H.ev[edge&(H.det==k+i)]]=True; out[f'my_{fam}_{a}']=f; out[f'edge_{fam}_{a}']=g
    out[f'my_coinc_{a}']=out[f'my_wall_{a}']&out[f'my_plastic_{a}']; out[f'edge_coinc_{a}']=out[f'edge_wall_{a}']|out[f'edge_plastic_{a}']; out[f'my_trig_{a}']=tr[:,i]
    for fam in('wall','plastic','liq','coinc','trig'): out[f'{fam}_{a}']=q[f'{fam}_{a}']
    out[f'edge_trig_{a}']=(abs(W[:,i]/WE[i]-.85)<.03)|(abs(PP[:,i]/PE[i]-.85)<.03)|(abs(abs(TP[:,i]-TW[:,i])-6)<1.5)
u=out[out.has_flags&(out.ms>1)]
for fam in('coinc','trig','wall','plastic','liq'):
    for a in 'ABCD': x,m=u[f'{fam}_{a}'],u[f'my_{fam}_{a}']; d=x!=m; cmp.append(dict(key=key,flag=f'{fam}_{a}',n=len(u),true_r4=int(x.sum()),true_mine=int(m.sum()),r4_only=int((x&~m).sum()),mine_only=int((~x&m).sum()),not_edge=int((d&~u[f'edge_{fam}_{a}']).sum()) if f'edge_{fam}_{a}' in u else None))
cmp=pd.DataFrame(cmp); cmp.to_csv(f'res1/{key}.cmp.csv',index=False); O['trig_arm_agree']=float((u.my_arm==u.trig_arm).mean()); O['some_arm_mine']=float((u.my_arm>=0).mean()); O['some_arm_r4']=float((u.trig_arm>=0).mean()); O['no_mm_with_arm_mine']=[int(out.no_mm.sum()),float((out.my_arm[out.no_mm]>=0).mean()) if out.no_mm.any() else None,np.bincount(out.my_arm[out.no_mm]+1,minlength=5).tolist()]
out.to_parquet(f'res1/{key}.parquet')
# --- the per-track table against the trigger list
c=['tag','event_id','arm','t_since_flash_ns','bunch','trig_this_arm','coinc_this_arm','n_coinc_arms','trig_arm']+[f'{f}_{a}' for f in('coinc','trig','wall','plastic','liq') for a in 'ABCD']; d=pd.read_parquet(R4+f'tracks_{key}.parquet',columns=c); d['tag']=d.tag.astype(str); d=d.merge(out,on='event_id',suffixes=('','_t')); B=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); O['tracks']=dict(rows=len(d),flag_mismatch=int(sum((B(d[f'{f}_{a}'])!=B(d[f'{f}_{a}_t']))[B(d.has_flags)].sum() for f in('coinc','trig','wall','plastic','liq') for a in 'ABCD')),bunch_mismatch=int((d.bunch.astype('Int64')!=d.bunch_t).sum()),this_arm_wrong=int(sum(((d.arm==a)&(B(d.trig_this_arm)!=B(d[f'trig_{a}']))).sum() for a in 'ABCD')),time_rel=[float(x) for x in ((d.t_since_flash_ns/1e6)/d.ms-1).quantile([0,.5,1])])
json.dump(O,open(f'res1/{key}.json','w'),indent=1,default=float); print(json.dumps(O,default=float)); print(cmp.to_string())
