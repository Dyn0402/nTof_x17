"""sc12.py ARM all|late [runs] -- det_a_intra of main (code2) with the options of DOWNSTREAM.sh, one child process per run and the wall match sub-run by sub-run, to stay below 12 GB. The match is keyed on (sub-run, event), so the split changes nothing (sc12_test.py). Outputs -> $X17_PASS1_ANA"""
import os,sys,time,resource,multiprocessing as mp,pandas as pd
arm,kind=sys.argv[1:3]; ANA=os.environ['X17_PASS1_ANA']; V='/media/ucla/work/ntof_pass2/stage3_r4'
os.environ.update(DET_INTRA_ARM=arm,DET_INTRA_TAN_MAX='0.5',DET_INTRA_AXIS='measured',DET_INTRA_T0_MAX='300.0',DET_INTRA_WALL='1',DET_INTRA_TOF_MIN_MS='12.0' if kind=='late' else 'nan')
from sept26_prelim_analysis import det_a_intra as I,det_a_scint as DS
_m,_o,_t=DS.match_run,I.one_run,I.one_throw
def match(run,subs,src,slim,geo):
    O=[];n=0;bad=0
    for s in subs:
        try: a,k=_m(run,[s],src,slim,geo)
        except ValueError as e:
            if 'angle-calibrated' not in str(e): raise
            bad+=1; continue
        n+=k
        if len(a): O.append(a)
    if not O and bad: raise ValueError(f'{run}: no calibrated tracks')
    return (pd.concat(O,ignore_index=True) if O else pd.DataFrame(columns=DS.KEEP_COLS)),n
if os.environ.get('SPLIT','1')=='1': DS.match_run=match
if kind=='all' and len(sys.argv)<4:      # keep the matched tracks for the time slices (slices.py)
    _k=I.tracks
    def tracks(run,subs,src): t=_k(run,subs,src); os.makedirs(ANA+'/trk',exist_ok=True); t.assign(run=run).to_parquet(f'{ANA}/trk/{arm}_{run}.parquet',index=False); return t
    I.tracks=tracks
CTX=mp.get_context('fork')
def _go(n,a):
    f={'one_run':_o,'one_throw':_t}[n]; t=time.time(); r=f(*a); r[-1] and print(r[-1]); print(f'    {f.__name__} {a[0]} {time.time()-t:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB',flush=True); return r
def iso(f):
    def g(*a):
        with CTX.Pool(1) as p: return p.apply(_go,(f.__name__,a))
    return g
I.one_run,I.one_throw=iso(_o),iso(_t)
if __name__=='__main__':
    P='run_79,run_81,run_84,run_86,run_88,run_96,run_98,run_100,run_102,run_104,run_106,run_108,run_110,run_112,run_114,run_116,run_118,run_122,run_124,run_126,run_128,run_130,run_132,run_135,run_139,run_141,run_143,run_145,run_147,run_150,run_152,run_154,run_156,run_158,run_160,run_162'; P=sys.argv[3] if len(sys.argv)>3 else P
    sys.argv=['x','--arm',arm,'--runs',P,'--t0-max','300','--axis','measured','--wall','--src',V,'--reco','/media/ucla/work/ntof_pass2/reco_tree','--imaging',ANA+'/imaging_campaign/per_run.csv','--tan-max-true','0.5','--out',f"{ANA}/{os.environ.get('SUB','')}same_chamber{'_late' if kind=='late' else ''}/pass1_{arm}",'--jobs','1']+(['--tof-min-ms','12'] if kind=='late' else [])
    sys.exit(I.main())
