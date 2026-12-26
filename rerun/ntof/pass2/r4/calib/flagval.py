"""flagval.py PART NPART -- the rebuilt flags for the whole campaign: against match's flags3 (strict definition), old against new, and the wrong-bunch test (own.py's): flag of the trigger nearest in time since the flash in the NEXT bunch.  -> cache/fv/<key>.json; `flagval.py sum` -> flag_validation.csv, wrong_bunch.csv"""
import sys,glob,os,json,numpy as np,pandas as pd
WE=dict(A=26,B=35,C=38,D=37);PE=dict(A=112,B=136,C=151,D=130); M='../../holistic/match/'; os.makedirs('cache/fv',exist_ok=True)
def one(f):
    k=os.path.basename(f)[9:-8]; T=pd.read_parquet(f,columns=['event_id','ntof_run','bunch','in_bunch','t_since_flash_ns','is_flash','has_flags']+[f'{x}_{a}' for x in('trig','coinc') for a in 'ABCD']); T=T[T.has_flags].reset_index(drop=True); r=k.split('_'); F=pd.read_parquet(f'{M}flags3/{k}.parquet',columns=['eventId']+[f'{x}_{a}' for x in('wmv','pmv','tw','tp') for a in 'ABCD']).drop_duplicates('eventId').set_index('eventId').reindex(T.event_id)
    s1=pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/stage1/candidates_{k}.parquet',columns=['eventId']+[f'coinc_{a}' for a in 'ABCD']).drop_duplicates('eventId').set_index('eventId').reindex(T.event_id); late=T.t_since_flash_ns>=25e6; o={'run':r[1],'n':len(T)}
    for a in 'ABCD':
        st=((F[f'wmv_{a}']>.85*WE[a])&(F[f'pmv_{a}']>.85*PE[a])&((F[f'tp_{a}']-F[f'tw_{a}']).abs()<6)).to_numpy(); old=s1[f'coinc_{a}'].fillna(False).to_numpy(bool); t,c=T[f'trig_{a}'].to_numpy(),T[f'coinc_{a}'].to_numpy(); o[a]=dict(strict=int(st.sum()),agree=int((st==t).sum()),strict_new=int((st&c).sum()),strict_old=int((st&old).sum()),late_strict=int((st&late).sum()),late_new=int((st&c&late).sum()),late_old=int((st&old&late).sum()),rest_new=int((~st&c&late).sum()),rest_old=int((~st&old&late).sum()),rest=int((~st&late).sum()))
    d=pd.read_parquet(f'stage3_r4/tracks_{k}.parquet',columns=['event_id','arm','gated','low_charge','t_since_flash_ns','dca_source_mm','ntof_run','bunch','trig_this_arm','coinc_this_arm','coinc_this_arm_old'],filters=[('gated','==',True),('t_since_flash_ns','>=',25e6),('dca_source_mm','<',40.)]); d=d[d.bunch.notna()&(d.t_since_flash_ns<76e6)]
    key=T.ntof_run.to_numpy('i8')*10000+T.bunch.to_numpy('i8'); b0=key.min(); ks=(key-b0)*1e8+T.t_since_flash_ns.to_numpy(); q=np.argsort(ks,kind='stable'); ks=ks[q]
    for a in 'ABCD':
        e=d[d.arm==a]; w=(e.ntof_run.to_numpy('i8')*10000+e.bunch.to_numpy('i8')+1-b0)*1e8+e.t_since_flash_ns.to_numpy(float); j=np.clip(np.searchsorted(ks,w),0,len(ks)-1); ok=abs(ks[j]-w)<5e6; o[a].update(trk=len(e),trk_trig=int(e.trig_this_arm.sum()),trk_new=int((e.coinc_this_arm==1).sum()),trk_old=int((e.coinc_this_arm_old==1).sum()),nxt=int(ok.sum()),nxt_trig=int(T[f'trig_{a}'].to_numpy()[q][j][ok].sum()),nxt_coinc=int(T[f'coinc_{a}'].to_numpy()[q][j][ok].sum()))
    json.dump(o,open(f'cache/fv/{k}.json','w'))
if sys.argv[1]!='sum':
    L=sorted(glob.glob('triggers/*.parquet'))[int(sys.argv[1])::int(sys.argv[2])]
    for f in L:
        if not os.path.exists(f'cache/fv/{os.path.basename(f)[9:-8]}.json'): one(f)
    print('done')
else:
    J=[json.load(open(f)) for f in sorted(glob.glob('cache/fv/*.json'))]; n=sum(j['n'] for j in J); R=[]; W=[]
    for a in 'ABCD':
        s=pd.DataFrame([j[a] for j in J]); t=s.sum(); r=pd.Series([int(j['run']) for j in J]); R.append(dict(arm=a,subruns=len(J),triggers=n,agree_with_flags3=t.agree/n,disagree=int(n-t.agree),matching=int(t.strict),coinc_eff_old=t.strict_old/t.strict,coinc_eff_new=t.strict_new/t.strict,late_eff_old=t.late_old/t.late_strict,late_eff_new=t.late_new/t.late_strict,late_other_old=t.rest_old/t.rest,late_other_new=t.rest_new/t.rest))
        g=s.groupby(r).sum(); W.append(dict(arm=a,late_pointing_tracks=int(t.trk),old_coinc=t.trk_old/t.trk,new_coinc=t.trk_new/t.trk,trig=t.trk_trig/t.trk,next_bunch_coinc=t.nxt_coinc/t.nxt,next_bunch_trig=t.nxt_trig/t.nxt,run_min=(g.trk_trig/g.trk)[g.trk>500].min(),run_max=(g.trk_trig/g.trk)[g.trk>500].max(),subrun_min=(s.trk_trig/s.trk)[s.trk>100].min()))
    pd.set_option('display.width',250); R,W=pd.DataFrame(R),pd.DataFrame(W); print(R.round(4).to_string()); print(W.round(4).to_string()); R.to_csv('flag_validation.csv',index=False); W.to_csv('wrong_bunch.csv',index=False)
