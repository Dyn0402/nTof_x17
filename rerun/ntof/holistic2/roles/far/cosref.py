"""cosref.py -- beam-off cosmic reference WITH scintillators: gated tracks of run_149 whose trigger is found in the n_TOF trees 224678-687 (ntof_cosmics/clock_match) -> cache/cosref.parquet (one row per matched trigger and arm, tracks where present)"""
import glob,csv,numpy as np,pandas as pd,uproot
K=np.array([[38.55,42.87],[75.,57.],[71.22,68.25],[45.64,58.01]]); reg={r['tag']:r['subrun'] for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv')) if r['run']=='149'}
import json; F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']
M=[]
for f in glob.glob('/home/dylan/PycharmProjects/nTof_x17/ntof_cosmics/results/clock_match/pairs_run_149_*.csv'):
    s,n=f.split('pairs_run_149_')[1][:-4].rsplit('_',1); M.append(pd.read_csv(f).assign(sub=s,nt=int(n)))
M=pd.concat(M,ignore_index=True); print('pairs',len(M),'res finite',M.res.notna().mean(),'|res|<100 of finite',(M.res.abs()<100).sum()/M.res.notna().sum()); M=M[M.res.isna()|(M.res.abs()<100)]; M=M.sort_values('res').drop_duplicates(['sub','eventId']); O=[]
for nt,m in M.groupby('nt'):
    for f in sorted(glob.glob(f'/media/dylan/data/x17/beam_july/ntof_data/run{nt}.parts/*.root')):
        u=uproot.open(f); D={}
        for i,a in enumerate('ABCD'):
            for fam in('WAL','PSS'): x=u[fam+a].arrays(['BunchNumber','detn','tof','amp'],library='np'); k=x['BunchNumber'].astype(float)*1e9+x['tof']; o=np.argsort(k); D[fam,i]=(k[o],x['detn'][o].astype(int),x['amp'][o]*np.array([0]+[F[fam+a][str(j)] for j in range(1,9 if fam=='WAL' else 3)])[np.clip(x['detn'][o].astype(int),0,8 if fam=='WAL' else 2)])
        bs=set(np.unique((D['WAL',0][0]//1e9))); q=m[m.bunch.isin(bs)]; k0=q.bunch.to_numpy(float)*1e9+q.tof.to_numpy()
        r=dict(sub=q['sub'].to_numpy(),ev=q.eventId.to_numpy(),trg=q.arm.to_numpy(),nt=nt)
        for i,a in enumerate('ABCD'):
            for fam,N in(('WAL',8),('PSS',2)):
                k,dn,am=D[fam,i]; l,h=np.searchsorted(k,k0-80),np.searchsorted(k,k0+80); A=np.zeros((len(q),N))
                for j in range(len(q)):
                    for z in range(l[j],h[j]): A[j,dn[z]-1]=max(A[j,dn[z]-1],am[z])
                if fam=='WAL': g=np.where((A[:,::2]>0)&(A[:,1::2]>0),A[:,::2]+A[:,1::2],0); r['w'+a]=g.max(1)
                else: r['p'+a]=A.max(1); r['P'+a]=(A/K[i]).max(1)
        O.append(pd.DataFrame(r))
O=pd.concat(O).drop_duplicates(['sub','ev']); print('triggers with trees',len(O)); print('trigger arm fires',[((O.trg==i)&(O['w'+a]>25)&(O['p'+a]>100)).sum()/(O.trg==i).sum() for i,a in enumerate('ABCD')])
for a in 'ACD':
    t=pd.read_parquet(f'cache/off_trk_{a}.parquet',columns=['tag','ev','run','s','yc','ya','doca','d_x','d_y','d_z','q_total']); t=t[t.run==149]; t['sub']=t.tag.map(reg); O=O.merge(t.drop(columns=['tag','run']).add_suffix('_'+a).rename(columns={'sub_'+a:'sub','ev_'+a:'ev'}),on=['sub','ev'],how='left')
O.to_parquet('cache/cosref.parquet'); print(len(O),O[['s_A','s_C','s_D']].notna().sum().to_dict())
for i,a in enumerate('ACD'):
    q=O[O['s_'+a].notna()]; j='ABCD'.index(a); own=(q['w'+a]>25)&(q['p'+a]>100); f=q['s_'+a].abs()>60; print(a,'own-trigger share of gated cosmic tracks %.3f'%own.mean(),'far %.3f'%own[f].mean(),'P>16 share (own) %.3f'%((q['P'+a]>16)&own).mean(),'P>14 %.3f'%((q['P'+a]>14)&own).mean(),'n',len(q))
