"""ptinj.py A|C RUN NREP -- A's recorded X-ray points put on real one-track events of chamber A or C (donors of bench2.py), at their recorded displacement from the electron, scaled by the ratio of the local gas gains; full pass-2 reconstruction.
found = a good track within 6 mm of the injected point in both views, next to another good track; found85 = the same with f >= 0.85 -> ptinj_{arm}_{run}.parquet"""
import os,sys; Qd='/media/ucla/work/ntof_pass2/holistic2/csecond/'; arm,run,NR=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.environ['CSBASE']=Qd+'runs/'; sys.path[:0]=[Qd,'/media/ucla/work/ntof_pass2/holistic/close']
from dgc2 import *; from blob import f3; import bench2_tags as BT; from wft import io as wio; import time
GM=pd.read_parquet(P+'/holistic/close/gain_map.parquet').g; GR=pd.read_parquet(P+'/holistic/close/gain_run.parquet').g; EM={'A':5.0,'C':5.3}
def norm(a,r,x,y): g=GM.get((a,np.floor(x/25),np.floor(y/25)),np.nan); return GR[(a,r)]*(1. if not np.isfinite(g) else g)/EM[a]
def main():
    t=time.time(); rng=np.random.default_rng(5); sub,tags=BT.TAGS[run]; ov=DG.Overlay(arm,run,sub,tags[0],n_max=1); st=ov.state(); init(BEAMB[arm],st,arm)
    from ntof_tracking import wft_beam as WB; c=WB.beam_config('A',run,sub); m=wio.strip_position_map(c); PA=[m[c.MX17_FEU_X],m[c.MX17_FEU_Y]]; PT=[st['pos_maps'][p] for p in 'xy']; OT=[np.argsort(np.where(np.isfinite(q),q,1e9)) for q in PT]; OA=[np.argsort(np.where(np.isfinite(q),q,1e9)) for q in PA]
    Z=np.load(O+'pt_A.npz'); W,nz=Z['W'].copy(),Z['noise']; from wft.calib import CalibrationBundle as CB; from scipy.interpolate import CubicSpline; TA,TC=CB.load(BEAMB['A']).t0_abs,CB.load(BEAMB[arm]).t0_abs; g0=lambda T,p:float(T[p].get('3',T[p].get(3))); SH=[g0(TC,p)-g0(TA,p) for p in 'xy']; print('time shift A ->',arm,'[ns] x, y',np.round(SH,1)); tt=60.*np.arange(W.shape[3])
    for k in (0,1):                       # the trigger latency differs between the chambers: move the pulses to the target's clock
        if abs(SH[k])>.5: W[:,k]=np.where((tt-SH[k]>=0)&(tt-SH[k]<=tt[-1]),CubicSpline(tt,W[:,k],axis=2)(np.clip(tt-SH[k],0,tt[-1])),0)
    S=pd.read_parquet(O+'pt_A.parquet'); V=np.load(O+f'wf_{arm}_{run}.npz'); ix={int(e):i for i,e in enumerate(V['e'])}; WD=V['W']; FT=V['ft']; T=pd.read_parquet(O+f'b2_{arm}_{run}_donors.parquet'); T=T[[json.loads(c)[0].get('rescued') is not None for c in T.cand]].reset_index(drop=True); T['fx']=[FT[ix[int(e)]][0] for e in T.e]; R=[]
    for i,r in S.head(7).iterrows():
        w=2 if abs(r.q-r.q_total2)<abs(r.q-r.q_total1) else 1; o=3-w; cen=[];okk=True
        for k,p in enumerate('xy'):
            pos=PA[k]; q=np.clip(W[i][k],0,None).sum(1); near=np.where(abs(pos-r[f'{p}_p0{w}'])<7)[0]
            if not len(near): okk=False; break
            j=near[q[near].argmax()]; cen.append(j)
        if not okk: continue
        for rep in range(NR):
            d=T[T.fx==r.x_ftst]; 
            if len(d)<5: break
            d=d.iloc[rng.integers(len(d))]; e=int(d.e); Wn={}; tgt=[]; g=1.; inside=True
            for k,p in enumerate('xy'):
                disp=PA[k][cen[k]]-r[f'{p}_p0{o}']; tg=(d.x0 if k==0 else d.y0)+disp; ps=PT[k][OT[k]]; ps=ps[np.isfinite(ps)]; inside&=ps[0]<tg<ps[-1]; tgt.append(tg)
            if not inside: continue
            xl=199.3-tgt[0]; yl=tgt[1]-199.3; s=norm(arm,run,xl,yl)/norm('A',r.run,r.x,r.y)
            for k,p in enumerate('xy'):
                w0=WD[ix[e]][k].copy(); a0=int(np.where(OA[k]==cen[k])[0][0]); b0=int(np.argmin(abs(np.where(np.isfinite(PT[k][OT[k]]),PT[k][OT[k]],1e9)-tgt[k]))); tr=((d.x0,d.tx) if k==0 else (d.y0,d.ty)); h=28*abs(tr[1])+7
                for u in range(-7,8):
                    if not(0<=a0+u<512 and 0<=b0+u<512): continue
                    ca,cb=OA[k][a0+u],OT[k][b0+u]
                    if not(np.isfinite(PA[k][ca]) and np.isfinite(PT[k][cb])): continue
                    sig=W[i][k][ca]*s
                    if st['noise'][p][cb]<=.5: continue                      # disconnected strip of the target chamber
                    if abs(PT[k][cb]-tr[0])<h: w0[cb]+=sig if abs(u)<=4 else 0
                    else: w0[cb]=sig+rng.normal(0,1,len(sig))*np.sqrt(max(st['noise'][p][cb]**2-(s*nz[i][k][ca])**2,0))
                Wn[p]=w0
            f=FT[ix[e]]; rr=DG.reco_event(3,Wn,dict(x=int(f[0]),y=int(f[1]))); print(i,'tgt',np.round(tgt,1),'electron',round(d.x0,1),round(d.y0,1),'peak at target',[int(np.nanmax(Wn[p][abs(PT[k]-tgt[k])<3])) for k,p in enumerate('xy')],'cands',[(c['plane'],c['rank'],c['track_id'],round(c['p0'],1),round(c['q_sum']),bool(c['track_gated']),round(c['tan_theta'],2),round(c['t0'])) for c in json.loads(rr['cand'])] if rr else None,flush=True); G=good(rr['cand']) if rr else []; b=[min(f3(x['q_profile'])[0],f3(y['q_profile'])[0]) for x,y in G if abs(x['p0']-tgt[0])<6+10*abs(x['tan_theta']) and abs(y['p0']-tgt[1])<6+10*abs(y['tan_theta'])]
            R.append(dict(pt=i,e=e,s=s,E=r.E,q=r.q,sep=r.s,n=len(G),found=bool(b) and len(G)>=2,f=max(b) if b else np.nan))
        if i%40==0: print(arm,i,len(R),'%.0f s'%(time.time()-t),flush=True)
    R=pd.DataFrame(R); 0 and R.to_parquet(O+f'ptinj_{arm}_{run}.parquet'); R['f85']=R.found&(R.f>=.85); g=R.groupby('pt').f85.mean(); print(arm,run,'injected',len(R),'points',R.pt.nunique(),'scale median %.2f'%R.s.median(),'found %.3f'%R.found.mean(),'with f>=.85 %.3f ± %.3f'%(R.f85.mean(),g.std()/np.sqrt(len(g))),R.groupby(pd.cut(R.E,[0,2.5,4,7,12,50]),observed=True).f85.agg(['mean','size']).round(2).to_dict())
if __name__=='__main__': main()
