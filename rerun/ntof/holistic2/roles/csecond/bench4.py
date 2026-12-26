"""bench4.py = bench2.py with RUN = digim: digitised donors with the chamber's measured misfit added (addres.py).  A|C RUN NPROC NPERBIN -- digi's overlay of two REAL late single-track events (bench.py, src=real), for the runs downloaded in runs/ (two file tags each, pooled).
Same donor selection, same merge rule, same reconstruction (beam bundle E2, pass-2 recipe). Pairs 12-400 mm in digi's bins. -> b2_{arm}_{run}.parquet, b2_{arm}_{run}_donors.parquet, wf_{arm}_{run}.npz (donor waveforms)"""
import os,sys
Qd='/media/ucla/work/ntof_pass2/holistic2/csecond/'; arm,run,J,N=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); os.environ['CSBASE']='/media/ucla/work/ntof_pass2/overlay_runs/' if run in('run_145','digi','digim') else Qd+'runs/'; sys.path.insert(0,Qd)
from dgc2 import *; import time; from concurrent.futures import ProcessPoolExecutor
TAGS={'run_116':('stat090_0022',['260801_15H16_006','260801_15H16_008']),'run_156':('stat090_0000',['260808_08H26_002','260808_08H26_005']),'run_145':('stat090_0000',['260805_14H06_000'])}
BINS=[0,12,24,40,80,120,200,400]; G={}
def span(p0,t): h=28*abs(t)+8*.78+2; return p0-h,p0+h
def merge(a,b):
    Wa,Wb=G['W'][a],G['W'][b]; pm=DG._ST['pos_maps']; W={}; ta,tb=G['T'][a],G['T'][b]
    for p in 'xy':
        w=Wa[p].copy(); x=pm[p]; ra,rb=span(ta[p+'0'],ta['t'+p]),span(tb[p+'0'],tb['t'+p]); A=(x>ra[0])&(x<ra[1]); B=(x>rb[0])&(x<rb[1]); wb=Wb[p]; w[B&~A]=wb[B&~A]; w[B&A]+=wb[B&A]; W[p]=w
    return W
def first(j):
    e,ft=j; r=DG.reco_event(1,G['W'][e],ft); g=good(r['cand']) if r else []
    if len(g)!=1: return e,None,len(g)
    x,y=g[0]; return e,dict(x0=x['p0'],tx=x['tan_theta'],y0=y['p0'],ty=y['tan_theta'],q=x['q_sum']+y['q_sum'],cand=json.dumps([{**c} for c in json.loads(r['cand']) if c.get('track_id')==x['track_id']])),1
def pair(j):
    a,b,ft=j
    try: r=DG.reco_event(3,merge(a,b),ft); return dict(a=a,b=b,ftst=ft['x'],cand=r['cand'] if r else None)
    except Exception as e: return dict(a=a,b=b,ftst=ft['x'],cand=None,err=repr(e)[:200])
def donors_digi(ND=1500 if len(sys.argv)<6 else int(sys.argv[5])):
    """fresh digitised lone 12B electrons on run_145's quiet triggers (not the 500 donors of digi's bench)"""
    import pickle; D=P+'/holistic/digi/'; Z=pickle.load(open(D+f'overlay_{arm}.pkl','rb')); s=pd.read_parquet(D+f'sel_{arm}.parquet'); s=s[s.kind=='lone_p'].iloc[-6000:-6000+ND]; x=pd.read_parquet(D+f'steps_{arm}.parquet'); k=x.key.to_numpy(); pin,res,v=pins(arm); rng=np.random.default_rng(77); W={}; ft={}
    init(SIMB[arm],Z['state'],arm)
    for q in s.itertuples():
        i,j=np.searchsorted(k,[q.key,q.key+1]); o=Z['events'][rng.integers(len(Z['events']))]; W[int(q.key)]={p:w.astype(np.float32) for p,w in DG.digitise_event(x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),o,pin[int(o['ftst_x'])]+float(rng.choice(res)),ADC[arm],1/(1+YX[arm]),v,np.random.default_rng(int(rng.integers(1<<31)))).items()}; ft[int(q.key)]=dict(x=int(o['ftst_x']),y=int(o['ftst_y']))
    if run=='digim':
        from addres import Res; rs=Res(arm); rg=np.random.default_rng(6); pm=Z['state']['pos_maps']; kw={p:float((rs.P[rs.P.plane==p].w/rs.P[rs.P.plane==p].tan).median()) for p in 'xy'}; n=0; print('residual maps',{p:len(g) for p,g in rs.g.items()},'w/tan',kw,flush=True)
        for e in list(W):
            r=DG.reco_event(1,W[e],ft[e]); g=good(r['cand']) if r else []
            if len(g)!=1: continue
            W[e]=rs.add(W[e],pm,{p:(c['p0'],c['tan_theta']*kw[p],c['t0']) for p,c in zip('xy',g[0])},rg); n+=1
        print('misfit added to',n,'of',len(W),flush=True)
    return W,ft,Z['state']
def donors():
    sub,tags=TAGS[run]; t=pd.read_parquet(P+f'/stage3_vt/tracks_{run}_{sub}.parquet',columns=['arm','tag','event_id','gated','t_since_flash_ns','x_ftst','y_ftst']); W={}; ft={}; st=None
    for k,tag in enumerate(tags):
        ov=DG.Overlay(arm,run,sub,tag,n_max=1); st=st or ov.state(); d=t[(t.arm==arm)&(t.tag==tag)&t.gated.fillna(False).astype(bool)]; d=d[(d.groupby('event_id').event_id.transform('size')==1)&d.t_since_flash_ns.between(25e6,76e6)]
        for p in 'xy':
            for e,f,w in ov.rdr[p].iter_events(set(d.event_id.astype(int))): W.setdefault(int(e)+k*10**7,{})[p]=w.astype(np.float32)
        ft.update({int(e)+k*10**7:dict(x=int(x),y=int(y)) for e,x,y in zip(d.event_id,d.x_ftst,d.y_ftst)})
    return W,ft,st
def main():
    t=time.time(); rng=np.random.default_rng(31); install(arm); W,ft,st=donors_digi() if run in('digi','digim') else donors(); G['W']=W; bun=SIMB[arm] if run in('digi','digim') else BEAMB[arm]
    ks=sorted(W) if run[:4]!='digi' else []; run[:4]!='digi' and np.savez_compressed(O+f'wf_{arm}_{run}.npz',e=np.array(ks),W=np.array([[W[k]['x'],W[k]['y']] for k in ks]),ft=np.array([[ft[k]['x'],ft[k]['y']] for k in ks]))
    with ProcessPoolExecutor(J,initializer=init,initargs=(bun,st,arm)) as ex: F=list(ex.map(first,ft.items(),chunksize=8))
    G['T']={e:g for e,g,n in F if g}; print(arm,run,'donors',len(F),'one good track',len(G['T']),'none',sum(n==0 for _,_,n in F),'two',sum(n>1 for _,_,n in F),'%.0f s'%(time.time()-t),flush=True)
    T=pd.DataFrame([{**g,'e':e,'f':(ft[e]['x'],ft[e]['y'])} for e,g in G['T'].items()]); T.drop(columns='f').to_parquet(O+f'b2_{arm}_{run}_donors.parquet'); gr=[g for _,g in T.groupby('f') if len(g)>5]; pool=[[] for _ in BINS[1:]]
    for g in gr:
        i=rng.integers(0,len(g),(40000,2)); i=np.unique(i[i[:,0]!=i[:,1]],axis=0); rng.shuffle(i); X,Y,E=g.x0.to_numpy(),g.y0.to_numpy(),g.e.to_numpy(); d=np.maximum(abs(X[i[:,0]]-X[i[:,1]]),abs(Y[i[:,0]]-Y[i[:,1]]))
        for m,(lo,hi) in enumerate(zip(BINS[:-1],BINS[1:])): pool[m]+=[(E[u],E[w]) for u,w in i[(d>=lo)&(d<hi)]]
    jobs=[]
    for k,m in enumerate(pool):
        rng.shuffle(m); n={0:0,6:N//4}.get(k,N); jobs+=[(int(a),int(b),ft[a]) for a,b in m[:n]]
    rng.shuffle(jobs); print('pairs',[len(m) for m in pool],'used',len(jobs),flush=True)
    with ProcessPoolExecutor(J,initializer=init,initargs=(bun,st,arm)) as ex: R=pd.DataFrame(ex.map(pair,jobs,chunksize=4))
    c=T.set_index('e'); R=R.join(c[['x0','y0','tx','ty','q']].add_suffix('_a'),on='a').join(c[['x0','y0','tx','ty','q']].add_suffix('_b'),on='b'); R.to_parquet(O+f'b2_{arm}_{run}.parquet'); print('done',len(R),'errors',R.err.notna().sum() if 'err' in R else 0,'%.0f s'%(time.time()-t),flush=True)
if __name__=='__main__': main()
