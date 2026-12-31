import pandas as pd,json
from lib import ARMS
C=[l.split() for l in open('counts.txt') if 'ERR' not in l]; C=pd.DataFrame(C,columns=['run','sub','acq','n','s']); C['n']=C.n.astype(int); C['s']=C.s.astype(float)
nh={'/'.join(l.split('/')[:2]) for l in open('nhfiles.txt')}; C['scint']=[f'{r}/{s}' in nh for r,s in zip(C.run,C['sub'])]
rc={r:json.load(open(f'rc_{r[4:]}.json')) for r in C.run.unique()}; H={(r,x['sub_run_name']):x['hvs'] for r in rc for x in rc[r]['sub_runs']}
for i,a in enumerate(ARMS): C['Vm_'+a]=[H[k]['5'][str(i+1)] for k in zip(C.run,C['sub'])]; C['Vd_'+a]=[H[k]['9'][str(i)] for k in zip(C.run,C['sub'])]
C['mesh_pulse']=C['sub'].str.contains('acmeshOn'); C['gas']=[rc[r]['gas'] for r in C.run]; C['latency']=[rc[r]['dream_daq_info']['latency'] for r in C.run]; C['samples']=[rc[r]['dream_daq_info']['n_samples_per_waveform'] for r in C.run]
print(C.groupby('run').agg(sub=('sub','nunique'),acq=('acq','size'),n=('n','sum'),h=('s',lambda x:x.sum()/3600),lat=('latency','first'),ns=('samples','first'),gas=('gas','first')))
G=C.groupby(['run','mesh_pulse']+[f'V{x}_{a}' for x in 'dm' for a in ARMS]+['gas','latency','samples']).agg(subruns=('sub','nunique'),acquisitions=('acq','size'),hours=('s',lambda x:round(x.sum()/3600,2)),triggers=('n','sum'),with_scintillators=('scint',lambda x:0)).reset_index()
q=C[C.scint].groupby(['run','mesh_pulse']+[f'V{x}_{a}' for x in 'dm' for a in ARMS]).agg(k=('sub','nunique')).reset_index(); G=G.drop(columns='with_scintillators').merge(q,how='left').rename(columns={'k':'subruns_with_scintillator_match'}).fillna({'subruns_with_scintillator_match':0}); G['subruns_with_scintillator_match']=G.subruns_with_scintillator_match.astype(int)
G.to_csv('scan_settings.csv',index=False); pd.set_option('display.width',250); print(G.drop(columns=['gas']).to_string(index=False)); print(G.triggers.sum(),G.hours.sum())
