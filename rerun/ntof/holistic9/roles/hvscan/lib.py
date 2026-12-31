import numpy as np,pandas as pd,glob,os,json,re
FEU=dict(A=(3,4),B=(5,6),C=(7,8),D=(1,2)); ARMS='ABCD'
P76=dict(A=185,B=217,C=245,D=210); WE=dict(A=26,B=35,C=38,D=37)
def acqs(pat=''):
    k=sorted({f.rsplit('__',1)[0] for f in glob.glob('cache/run_*.npz') if 'tmp' not in f}); return [os.path.basename(x) for x in k if re.search(pat,x) and all(os.path.exists(f'{x}__{i}.npz') for i in range(1,9))]
def load(k,feu): z=np.load(f'cache/{k}__{feu}.npz'); return {a:z[a] for a in z.files}
def clusters(z,nsig=5.,tlo=-1,thi=99,gap=2,pitch_split=True):
    """contiguous strips (gap <= 2 strips, dead strips bridged) over nsig with peak sample in [tlo,thi]; -> DataFrame ev(index), n, a(max), q, qsum, st(mean), t0, t1"""
    s=z['sig'][z['h_st']] if len(z['sig'])==512 else pd.Series(z['sig'],index=z['strip']).reindex(range(512)).to_numpy()[z['h_st']]
    m=(z['h_a']>nsig*s)&(z['h_tp']>=tlo)&(z['h_tp']<=thi); ev=z['h_ev'][m]; st=z['h_st'][m].astype(int)
    live=np.zeros(512); live[z['strip'][~z['dead']]]=1; L=np.cumsum(live)  # live-strip coordinate
    o=np.lexsort((st,ev)); ev,st=ev[o],st[o]; a=z['h_a'][m][o]; q=z['h_q'][m][o]; tr=z['h_tr'][m][o]; tp=z['h_tp'][m][o]; sat=z['h_sat'][m][o]
    new=np.r_[True,(np.diff(ev)!=0)|(np.diff(L[st])>gap)]; c=np.cumsum(new)-1; g=pd.DataFrame(dict(c=c,ev=ev,st=st,a=a,q=q,tr=tr,tp=tp,sat=sat,w=st*q)).groupby('c')
    r=g.agg(ev=('ev','first'),n=('st','size'),lo=('st','min'),hi=('st','max'),a=('a','max'),q=('q','sum'),t0=('tr','min'),t1=('tr','max'),tp0=('tp','min'),tp1=('tp','max'),sat=('sat','sum'),w=('w','sum')); r['pos']=r.w/r.q.clip(1e-6); return r.drop(columns='w')
def flags(k,z):
    r,s,_=k.split('__'); f=f'flags/{r}__{s}.parquet'
    if not os.path.exists(f): return None
    return pd.read_parquet(f).set_index('eventId').reindex(z['evid'])
def sel(F,t0=25,t1=76,plast=1.1,wall=1.15):
    """single-arm triggers with the common offline thresholds: returns arm index array (-1 = not selected)"""
    t=F.t_dream_ns.to_numpy()/1e6; ok=(F.is_flash==0).to_numpy()&(t>t0)&(t<t1)&(F.n_coinc_arms==1).to_numpy(); arm=np.full(len(F),-1); ta=F.trig_arm.fillna(-1).to_numpy(int)
    for i,a in enumerate(ARMS): m=ok&(ta==i)&(F[f'wall_mv_{a}'].to_numpy()>wall*WE[a])&(F[f'plastic_mv_{a}'].to_numpy()>plast*P76[a]); arm[m]=i
    return arm
def setting(k,cfg={}):
    r,s,_=k.split('__'); 
    if r not in cfg:
        p=f"rc_{r[4:]}.json"; cfg[r]={x['sub_run_name']:x['hvs'] for x in json.load(open(p))['sub_runs']} if os.path.exists(p) else None
    h=cfg[r]
    if h is None: return {a:(None,None) for a in ARMS}
    h=h[s]; return {a:(h['5'][str(i+1)],h['9'][str(i)]) for i,a in enumerate(ARMS)}
