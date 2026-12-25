"""g4t.py -- simulated triggers: track fraction and origin of the trackless ones, 12B and captures, with data-like edges (MeV) and per-arm smearing."""
import glob,json,numpy as np,pandas as pd,sys
rng=np.random.default_rng(1); WE=.285; PE=3.2
def load(k):
    f=sorted(glob.glob(f'g4/{k}_*.parquet')); d=pd.concat([pd.read_parquet(x) for x in f],ignore_index=True); n=sum(json.load(open(x[:-8]+'.json'))['nsim'] for x in f); 
    g=d[['g0','g1','g2','g3']].to_numpy(); g=np.clip(g+rng.normal(size=g.shape)*.15*np.sqrt(g*.4751),0,None); p=d[['pL','pR']].to_numpy(); p=np.clip(p+rng.normal(size=p.shape)*.18*np.sqrt(p*3.3494),0,None); d['w']=g.max(1); d['p']=p.max(1); d['ng']=(g>=WE).sum(1); d['ev']=d.file*10**8+d.eventID; return d,n
if __name__=='__main__':
    for k in ('b12','lib'):
        d,n=load(k); 
        for WE_,PE_ in ((.2376,1.675),(.285,2.4),(.285,3.2)):
            f=d[(d.w>=WE_)&(d.p>=PE_)]; e=lambda m:f'{100*m.mean():.1f}+-{100*(m.mean()*(1-m.mean())/len(m))**.5:.1f}'
            print(k,'edges',WE_,PE_,'n',len(f),'per 1e7 sim' if k=='lib' else 'per sim',len(f)/n*(1e7 if k=='lib' else 1),'track(20mm,|tan|<.5)',e(f.nlepok>0),'lepton 20mm',e(f.nlep20>0),'any charged in gas',e(f.gas>0),'no gas',e(f.gas==0),'by arm',[e(f[f.arm==a].nlepok>0) for a in range(4)])
        q=f[f.gas==0]; print('trackless origin wall:',(q.src_vol.fillna('-').replace(r'Mech.*','Mech',regex=True).replace(r'PCB.*','PCB',regex=True).value_counts(normalize=True).head(8).round(2)).to_dict(),q.src_proc.value_counts(normalize=True).round(2).to_dict())
        q=f[f.nlepok==0]; print('no |tan|<.5 track: origin',(q.src_vol.fillna('-').replace(r'Mech.*','Mech',regex=True).replace(r'PCB.*','PCB',regex=True).value_counts(normalize=True).head(8).round(2)).to_dict())
        if k=='lib': print(f.assign(v=f.capture_vol.replace(r'Mech.*','Mech',regex=True).replace(r'PCB.*','PCB',regex=True)).groupby('v').agg(n=('w','size'),trk=('nlepok',lambda s:(s>0).mean()),nogas=('gas',lambda s:(s==0).mean())).sort_values('n',ascending=False).head(12).round(2).to_string())
