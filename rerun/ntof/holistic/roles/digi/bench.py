"""bench.py A|C real|digi|shared NPROC NPERBIN [scale] -- two single tracks overlaid, pass-2 reconstruction.
real   : two real late (25-76 ms) single-track events of run_145 tag 000 with the same clock phases (ftst x and y); every donor must give exactly one good track on its own
digi   : the same with two digitised lone 12B events; each donor has its OWN t0, as two real events have (like for like)
shared : digitised, but both donors have one common t0, as two electrons of one decay have
second donor's waveforms x scale. b's strips replace a's, and are added where both have charge (rule of pair_deficit/team/reco/bench.py). -> bench_{arm}_{src}_s{scale}.parquet"""
from dgc import *; import pickle,time; from concurrent.futures import ProcessPoolExecutor
arm,src,J,N=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); scale=float(sys.argv[5]) if len(sys.argv)>5 else 1.; BINS=[0,12,24,40,80,120,200,400]; ND=500
G={}
def span(p0,t): h=28*abs(t)+8*.78+2; return p0-h,p0+h
def merge(a,b):
    Wa,Wb=G['W'][a] if a in G['W'] else None,G['W'][b]; pm=DG._ST['pos_maps']; W={}; ta,tb=G['T'][a],G['T'][b]
    for i,p in enumerate('xy'):
        w=Wa[p].copy(); x=pm[p]; ra,rb=span(ta[p+'0'],ta['t'+p]),span(tb[p+'0'],tb['t'+p]); A=(x>ra[0])&(x<ra[1]); B=(x>rb[0])&(x<rb[1]); wb=Wb[p]*scale
        if scale==1.: w[B&~A]=wb[B&~A]; w[B&A]+=wb[B&A]
        else: w[B]+=wb[B]
        W[p]=w
    return W
def first(j):
    e,ft=j; r=DG.reco_event(1,G['W'][e],ft); g=good(r['cand']) if r else []
    if len(g)!=1: return e,None,len(g)
    x,y=g[0]; return e,dict(x0=x['p0'],tx=x['tan_theta'],y0=y['p0'],ty=y['tan_theta'],q=x['q_sum']+y['q_sum'],cand=json.dumps([{**c} for c in json.loads(r['cand']) if c.get('track_id')==x['track_id']])),1
def digit(j): return j['key'],DG.digitise_event(j['steps'],j['ov'],j['t0'],ADC[arm],1/(1+YX[arm]),j['v'],np.random.default_rng(j['seed']))
def pair(j):
    a,b,ft=j[:3]
    try:
        if src=='shared':
            ja,jb,t0=j[3:]; G['W']={a:digit({**ja,'t0':t0})[1],b:digit({**jb,'t0':t0})[1]}
        r=DG.reco_event(3,merge(a,b),ft); return dict(a=a,b=b,ftst=ft['x'],cand=r['cand'] if r else None)
    except Exception as e: return dict(a=a,b=b,ftst=ft['x'],cand=None,err=repr(e)[:200])
def main():
    t=time.time(); rng=np.random.default_rng(31); Z=pickle.load(open(O+f'overlay_{arm}.pkl','rb')); st=Z['state']; jb={}
    if src=='real':
        ov=DG.Overlay(arm,RUN,SUB,TAG,n_max=1); d=pd.read_parquet(P+f'/stage3_vt/tracks_{RUN}_{SUB}.parquet',columns=['arm','tag','event_id','gated','t_since_flash_ns','x_ftst','y_ftst']); d=d[(d.arm==arm)&(d.tag==TAG)&d.gated.fillna(False).astype(bool)]; d=d[(d.groupby('event_id').event_id.transform('size')==1)&d.t_since_flash_ns.between(25e6,76e6)]
        W={}
        for p in 'xy':
            for e,f,w in ov.rdr[p].iter_events(set(d.event_id.astype(int))): W.setdefault(int(e),{})[p]=w
        ft={int(e):dict(x=int(x),y=int(y)) for e,x,y in zip(d.event_id,d.x_ftst,d.y_ftst)}; G['W']=W; bun=BEAMB[arm]
    else:
        s=pd.read_parquet(O+f'sel_{arm}.parquet'); s=s[s.kind=='lone_p'].iloc[-2*ND:].iloc[:ND]; x=pd.read_parquet(O+f'steps_{arm}.parquet'); k=x.key.to_numpy(); pin,res,v=pins(arm); bun=SIMB[arm]; ft={}
        for q in s.itertuples():
            i,j=np.searchsorted(k,[q.key,q.key+1]); o=Z['events'][rng.integers(len(Z['events']))]; jb[q.key]=dict(key=q.key,steps=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),v=v,seed=int(rng.integers(1<<31))); ft[q.key]=dict(x=o['ftst_x'],y=o['ftst_y'])
    install(arm)
    if src!='real':
        with ProcessPoolExecutor(J,initializer=init,initargs=(bun,st,arm)) as ex: G['W']=dict(ex.map(digit,jb.values(),chunksize=8))
    with ProcessPoolExecutor(J,initializer=init,initargs=(bun,st,arm)) as ex: F=list(ex.map(first,ft.items(),chunksize=8))
    G['T']={e:g for e,g,n in F if g}; print(arm,src,scale,'donors',len(F),'one good track',len(G['T']),'none',sum(n==0 for _,_,n in F),'%.0f s'%(time.time()-t),flush=True)
    T=pd.DataFrame([{**g,'e':e,'f':(ft[e]['x'],ft[e]['y'])} for e,g in G['T'].items()]); T.drop(columns='f').to_parquet(O+f'bench_{arm}_{src}_donors.parquet'); gr=[g for _,g in T.groupby('f') if len(g)>5]; pool=[[] for _ in BINS[1:]]
    for g in gr:
        i=rng.integers(0,len(g),(40000,2)); i=np.unique(i[i[:,0]!=i[:,1]],axis=0); rng.shuffle(i); X,Y,E=g.x0.to_numpy(),g.y0.to_numpy(),g.e.to_numpy(); d=np.maximum(abs(X[i[:,0]]-X[i[:,1]]),abs(Y[i[:,0]]-Y[i[:,1]]))
        for m,(lo,hi) in enumerate(zip(BINS[:-1],BINS[1:])): pool[m]+=[(E[u],E[w]) for u,w in i[(d>=lo)&(d<hi)]]
    jobs=[]
    for m in pool:
        rng.shuffle(m)
        for a,b in m[:N]: jobs.append((int(a),int(b),ft[a])+((jb[a],{**jb[b],'ov':jb[b]['ov']},pin[int(ft[a]['x'])]+float(rng.choice(res))) if src=='shared' else ()))
    rng.shuffle(jobs) if src!='shared' else None; print('pairs available per bin',[len(m) for m in pool],'used',len(jobs),flush=True)
    with ProcessPoolExecutor(J,initializer=init,initargs=(bun,st,arm)) as ex: R=pd.DataFrame(ex.map(pair,jobs,chunksize=4))
    c=T.set_index('e'); R=R.join(c[['x0','y0','tx','ty','q']].add_suffix('_a'),on='a').join(c[['x0','y0','tx','ty','q']].add_suffix('_b'),on='b'); R['scale']=scale; R.to_parquet(O+f'bench_{arm}_{src}_s{scale:g}.parquet'); print('done',len(R),'errors',R.err.notna().sum() if 'err' in R else 0,'%.0f s'%(time.time()-t),flush=True)
if __name__=='__main__': main()
