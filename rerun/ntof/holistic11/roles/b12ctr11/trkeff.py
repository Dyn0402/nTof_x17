"""trkeff.py -- wall efficiency from tracks that did not make the trigger: gated tracks of A, C (D) whose own plastic fired within 25 ns, trigger from another arm, 26-74 ms, runs >= 84. By distance from the capsule axis, and own-arm triggers as comparison (biased). -> trkeff.csv"""
import glob,re,os,numpy as np,pandas as pd; S='/media/ucla/work/ntof_pass2/stage3_r5/'
if not os.path.exists('trk.parquet') or 't' not in pd.read_parquet('trk.parquet').columns:
    O=[]; use=['arm','gated','t_since_flash_ns','dca_source_mm','x_local','y_local','tanx','tany','trig_arm','pred_plastic','pred_sipm_bar']+[f'{k}_{a}' for k in('wall','plastic','trig') for a in 'ABCD']
    for f in sorted(glob.glob(S+'tracks_run_*.parquet')):
        if int(re.search(r'run_(\d+)',f)[1])<84: continue
        d=pd.read_parquet(f,columns=use); d=d[d.gated.astype(bool)&(d.t_since_flash_ns>26e6)&d.arm.isin(list('ACD'))]; d['t']=d.t_since_flash_ns/1e6; O.append(d)
    pd.concat(O,ignore_index=True).to_parquet('trk.parquet')
d=pd.read_parquet('trk.parquet'); b=lambda c:d[c].fillna(False).astype(bool).to_numpy(); R=[]
ow,op,ot=[np.select([d.arm==a for a in 'ACD'],[b(f'{k}_{a}') for a in 'ACD'],False).astype(bool) for k in('wall','plastic','trig')]; oth=(b('trig_A')|b('trig_B')|b('trig_C')|b('trig_D'))&~ot; pr=(d.pred_plastic.notna()&d.pred_sipm_bar.notna()).to_numpy(); s=d.dca_source_mm.abs().to_numpy()
print(len(d),'other trigger',oth.sum(),'with own plastic',(oth&op).sum(),'pred',pr.mean(), d.pred_sipm_bar.head(3).tolist())
for a in('A','C','D','ACD'):
    for lo,hi in((0,40),(40,1e9),(0,1e9)):
        for nm,q in(('other arm',oth),('own arm',ot)):
            m=q&op&(s>=lo)&(s<hi)&d.arm.isin(list(a)).to_numpy(); k=(m&ow).sum(); n=m.sum(); p=k/max(n,1); R.append(dict(arm=a,dca=f'{lo}-{hi:.0f}',trigger=nm,n=n,eff=p,e=(max(p*(1-p),.25/max(n,1))/max(n,1))**.5))
R=pd.DataFrame(R); R.to_csv('trkeff.csv',index=False); print(R[R.trigger=='other arm'].round(3).to_string())
