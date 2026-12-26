"""arrcal.py -- calibration of the arrival time.  A, C: match's weights and phase medians, unchanged.  D: the same method trained here on even events, tested on odd events.  The A, C test on this sample checks the reproduction.
-> cal/arrival.json, arrival_test.csv"""
import numpy as np,pandas as pd,json,glob
M='../../holistic/match/'; NF=['t0','q5','q10','q25','q50','q75','q90','q95']; sg=lambda x:(np.percentile(x,84)-np.percentile(x,16))/2
D=pd.read_parquet('cache/arrtag.parquet'); S=pd.read_parquet(M+'feat_AC.parquet'); out={}; T=[]
def phase(d,pre):    # medians of the in-time sample per sampling phase
    return {p:{int(k):[float(g[pre(p,f)].median()) for f in NF] for k,g in d.groupby(pre(p,'ftst'))} for p in 'xy'}
def mat(d,ph):
    X=np.empty((len(d),16))
    for i,p in enumerate('xy'): m=np.array([ph[p][k] for k in range(6)]); X[:,i*8:i*8+8]=d[[f'{p}_{f}' for f in NF]].to_numpy(float)-m[d[p+'_ftst'].to_numpy(int)]
    return X
B=[(-300,-150),(-150,-60),(-60,-30),(30,80),(80,140),(140,220),(220,300),(300,400)]
def resp(Z,off,s,bins=B[1:]):
    xs,ys,ws=[],[],[]
    for l,h in bins:
        k=s&(off>=l)&(off<h)
        if k.sum()>12: xs.append(np.median(off[k])); ys.append(np.median(Z[k],0)); ws.append(k.sum())
    xs,ys,ws=np.array(xs),np.array(ys),np.array(ws,float); return (ws[:,None]*xs[:,None]*ys.reshape(len(xs),-1)).sum(0)/(ws*xs**2).sum()
for a in 'ACD':
    d=D[D.arm==a].reset_index(drop=True); I=d.intime.to_numpy(bool); off=d.off.to_numpy(float); ev=(d.event_id%2==0).to_numpy(); core=~I&(off>-150)&(off<400)
    def train(ph):
        X=mat(d,ph); med=np.median(X[I],0); X=np.clip(X-med,-600,600); r=resp(X,off,core&ev); C=np.cov(X[I&ev].T)+np.eye(16)*25; w=np.linalg.solve(C,r); return med,w/(w@r)
    own=phase(d[I],lambda p,f:f'{p}_{f}'); mo,wo=train(own); use=[('trained here',own,mo,wo)]
    if a in 'AC':
        e=np.load(M+f'est_{a}.npz'); s=S[(S.arm==a)&S.intime]; ph=phase(s,lambda p,f:p.upper()+f); assert list(e['F'])==[p+f for p in 'XY' for f in NF]; use.append(('match',ph,e['med'],e['w']))
    for nm,ph,med,w in use:
        X=np.clip(mat(d,ph)-med,-600,600); t=X@w; te=~ev; s=resp(t,off,core&te)[0]; b=t-np.median(t[I&te]); cut=np.percentile(abs(b[I&te]),90); tail=(abs(b[I&te])>240).mean()
        T.append(dict(arm=a,weights=nm,n_in=int((I&te).sum()),n_off=int((core&te).sum()),median_in=np.median(t[I&te]),width=sg(t[I&te]),slope=s,resolution=sg(t[I&te])/s,cut90=cut,in_time_beyond_240=tail,**{f'rej_{l}':1-(abs(b[~I&te&(off>=l)&(off<h)])<cut).mean() for l,h in ((60,150),(150,300),(300,600),(-600,-150))}))
    c=(d.x_t0+d.x_q50*0+0); old=((d.x_q50+d.y_q50)/2).to_numpy(float); s=resp((old-np.median(old[I]))[:,None],off,core)[0]; T.append(dict(arm=a,weights='present (mean of the two 50 % times)',n_in=int(I.sum()),width=sg(old[I]),slope=s,resolution=sg(old[I])/s))
    # error table: s68 of in-time tracks against charge and compactness
    k=I if a!='D' else I&~ev; q=np.log((d.x_q_sum+d.y_q_sum).clip(lower=1).to_numpy(float)); f=np.fmin(d.x_f,d.y_f).to_numpy(float); Q=np.r_[0,np.quantile(q[k],[.1,.25,.5,.75,.9]),20]; FE=np.r_[0,np.quantile(f[k],[.2,.4,.6,.8,.93]),.85,1.01]; FE=np.unique(FE.round(3)); g=np.full((len(Q)-1,len(FE)-1),np.nan)
    for i in range(len(Q)-1):
        for j in range(len(FE)-1):
            m=k&(q>=Q[i])&(q<Q[i+1])&(f>=FE[j])&(f<FE[j+1])
            if m.sum()>=40: g[i,j]=sg(t[m])
    G=pd.DataFrame(g).ffill(axis=0).bfill(axis=0).ffill(axis=1).bfill(axis=1).to_numpy(); print(a,'error [ns], rows charge, columns f',FE); print(np.round(g).tolist())
    out[a]=dict(source=nm,phase={p:{str(z):v for z,v in ph[p].items()} for p in ph},med=[float(z) for z in med],w=[float(z) for z in w],cosmic_offset=0.,err=dict(lnq_edges=Q.tolist(),f_edges=FE.tolist(),s68=G.round(1).tolist()))
json.dump(out,open('cal/arrival.json','w'))
# beam-off offset
import trackcols as TC
C=pd.concat([pd.read_parquet(f).astype({'tag':str,'arm':str,'key':str}) for f in sorted(glob.glob('cache/late/*cos*.parquet'))[::3]],ignore_index=True); C=C[(C.nt==1)&C.x_f.notna()&C.y_f.notna()&~C.low_charge]
for a in 'ACD':
    c=C[C.arm==a].reset_index(drop=True); t,_=TC.arrival(a,c,False); m=np.nanmedian(t); out[a]['cosmic_offset']=float(m); T.append(dict(arm=a,weights='beam-off singles',n_in=len(c),median_in=m,width=sg(t[np.isfinite(t)])))
json.dump(out,open('cal/arrival.json','w')); T=pd.DataFrame(T); pd.set_option('display.width',250); print(T.round(3).to_string()); T.to_csv('arrival_test.csv',index=False)
