"""counters_merge.py <dir of the counters cluster> <out dir> -- join the jobs of each birth class -> <out>/{events,arms,tracks}_<class>.parquet (event numbers made unique: job*1e7 + event; src = the class the point was drawn from, < 0.2 % of the points lie on a surface and have vol = the neighbour) and <out>/classes.csv
classes.csv: decays per class, 12B made per 100 in the capsule (field/production.csv: LOWER LIMIT, neutrons scattered in the modelled set-up only), triggered arms, tracked triggered arms (rates per decay with errors),
 weight = made per capsule 12B / decays of the class: multiply counts by weight to add the classes in Geant4's proportions, per 12B born in the capsule."""
import sys,glob,os,numpy as np,pandas as pd
I,O=sys.argv[1:3]; os.makedirs(O,exist_ok=True); PP=pd.read_csv(os.path.dirname(os.path.abspath(__file__))+'/field/production.csv').set_index('cls'); P=PP.rel_caps; R=[]
for c in('caps','plastic','wall','liquid','lsvessel','chamber','wrap'):
    F=sorted(glob.glob(f'{I}/{c}_0*_skim.csv')); 
    if not F: print(c,'missing'); continue
    n=0; T={k:[] for k in('events','arms','tracks')}
    for j,f in enumerate(F):
        n+=int(open(f).read().split()[1].split(',')[0])
        for k in T: d=pd.read_parquet(f.replace('_skim.csv',f'_{k}.parquet')); d['event']=d.event.astype('int64')+j*10**7; T[k].append(d)
    T={k:pd.concat(v,ignore_index=True) for k,v in T.items()}; E,A,K=T['events'],T['arms'],T['tracks']; pur=(E.src==('plastic_wrap' if c=='wrap' else c)).mean(); assert pur>.99,E.src.value_counts(); E['src']=c; assert E.beta_ke.notna().mean()>.9,E.beta_ke.notna().mean(); assert E.event.is_unique
    t=A[(A.wall_max>=.285)&(A.plas_max>=3.2)].merge(E[['event','birth_arm']],on='event'); own=(t.arm==t.birth_arm); tr=t.ntrk>0; r=dict(cls=c,carbon_g=PP.carbon_g[c],jobs=len(F),decays=n,made_per_100_caps=100*P[c],triggered_arms=len(t),trig_per_1e4=1e4*len(t)/n,tracked=int(tr.sum()),tracked_per_1e4=1e4*tr.sum()/n,tracked_err=1e4*tr.sum()**.5/n,own_arm_share=own.mean(),beta_ke_known=E.beta_ke.notna().mean(),weight=P[c]/n); R.append(r)
    for k,d in T.items(): d.to_parquet(f'{O}/{k}_{c}.parquet',index=False)
R=pd.DataFrame(R); R['trig_share_%']=100*R.trig_per_1e4*R.made_per_100_caps/(R.trig_per_1e4*R.made_per_100_caps).sum(); R['tracked_share_%']=100*R.tracked_per_1e4*R.made_per_100_caps/(R.tracked_per_1e4*R.made_per_100_caps).sum(); R.to_csv(O+'/classes.csv',index=False,float_format='%.5g'); print(R.round(3).T.to_string(header=False))
