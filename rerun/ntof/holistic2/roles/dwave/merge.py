"""merge.py -- chunk{k}/run_*/ + live_loc/ -> live_sub/run_*/<sub>/D/ (one candidates file per acquisition, only complete ones)"""
import glob,os,shutil,pandas as pd,collections
d=collections.defaultdict(list)
for f in sorted(glob.glob('chunk*/run_*/*/D/*.candidates.parquet')): d['/'.join(f.split('/')[1:])].append(f)
for f in glob.glob('live_loc/run_*/*/D/*.candidates.parquet'):
    c=pd.read_parquet(f)
    if len(c): d['/'.join(f.split('/')[1:])]=[f]*4
S=pd.read_parquet('subset_events_all.parquet'); keep=[]
for k,v in d.items():
    tag=k.split('_D.')[0][-17:]; print(k,len(v))
    if len(v)<4: continue
    o='live_sub/'+k; os.makedirs(os.path.dirname(o),exist_ok=True); pd.concat([pd.read_parquet(f) for f in sorted(set(v))]).to_parquet(o); shutil.copy(v[0].replace('.candidates.parquet','.meta.json'),o.replace('.candidates.parquet','.meta.json')); keep.append(tag)
S[S.tag.isin(keep)].to_parquet('subset_done.parquet')
