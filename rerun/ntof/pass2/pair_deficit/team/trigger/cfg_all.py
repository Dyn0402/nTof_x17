"""Trigger settings read back in every production run (first sub-run with a config): edges, singles only, pulser off."""
import json,glob,re
from XRootD import client
fs=client.FileSystem('root://eospublic.cern.ch'); B='/eos/experiment/ntof/data/x17/july_beam/runs/'
runs=sorted({int(re.search(r'run_(\d+)_stat',f)[1]) for f in glob.glob('/media/ucla/work/ntof_pass2/ana/slim/*.parquet')}); S={}
for r in runs:
    for s in ('stat090_0000','stat090_0001','stat090_0002'):
        f=client.File(); st,_=f.open(f'root://eospublic.cern.ch/{B}run_{r}/{s}/n1081b_config.json')
        if not st.ok: continue
        b=json.loads(f.read()[1])['boards']; I=lambda ip,x:b.get(ip,{}).get('sections',{}).get('SEC_'+x,{}); th=lambda ip,x:(I(ip,x).get('input_configuration') or {}).get('data',{}).get('threshold'); en=lambda ip,x:tuple(e['lemo'] for e in ((I(ip,x).get('function_configuration') or {}).get('data') or {}).get('lemo_enables',[]) if e['enable'])
        k=('wall',tuple(th('192.168.10.240',a) for a in 'ABCD'),'plastic',tuple(th('192.168.10.241',a) for a in 'ABCD'),'M3 AND',tuple(en('192.168.10.242',a) for a in 'ABCD'),'M4.C',en('192.168.10.243','C'),'M4.D',en('192.168.10.243','D')); S.setdefault(k,[]).append(r); break
    else: S.setdefault('no config',[]).append(r)
for k,v in S.items(): print(v,k)
