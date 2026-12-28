"""mudigi.py A|C NPROC SCALE [nmax kind] -- the muon events through the digitiser and reconstruction of geant's 12B sample (dgc3.py), gain x SCALE -> mudig_{arm}[_test].parquet"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/geant'); from dgc3 import *; import pickle,time; from concurrent.futures import ProcessPoolExecutor
S2='/media/ucla/work/ntof_pass2/holistic3/second/'; arm,J,SC=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); test=len(sys.argv)>4
def main():
    s=pd.read_parquet(S2+f'musel_{arm}.parquet'); s=s[s.kind==sys.argv[5]].head(int(sys.argv[4])) if test else s; x=pd.read_parquet(S2+f'musteps_{arm}.parquet'); k=x.key.to_numpy(); Z=pickle.load(open(O+f'overlay_{arm}.pkl','rb')); ev,st=Z['events'],Z['state']; pin,res,v=pins(arm); install(arm); t=time.time()
    def job(q):
        rng=np.random.default_rng([{'A':1,'C':2}[arm],271226,int(q.key)]); o=ev[rng.integers(len(ev))]; i,j=np.searchsorted(k,[q.key,q.key+1])
        if i==j: return None
        return dict(eid=int(o['eid']),steps=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),adc_per_e=ADC[arm]*SC,xy_split=1/(1+YX[arm]),v_true=v,seed=int(rng.integers(1<<31)),truth=dict(kind=q.kind,key=int(q.key),ov=int(o['eid'])))
    js=[y for y in map(job,s.itertuples()) if y]
    with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex: r=pd.DataFrame(ex.map(DG.run_one,js,chunksize=4))
    for c in ('cand','error'):
        if c not in r: r[c]=None
    r[['kind','key','ov','cand','error']].to_parquet(S2+f'mudig_{arm}{"_test" if test else ""}.parquet'); print(arm,len(r),'errors',r.error.notna().sum(),'%.0f s'%(time.time()-t))
if __name__=='__main__': main()
