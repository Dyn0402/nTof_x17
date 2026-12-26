"""reco_live.py -- ntof_reco.py with live_cm (same arguments); LIVE=0 runs plain pass 2"""
import os,sys
R=os.environ.get('WFT_REPO','/home/dylan/PycharmProjects/nTof_x17'); sys.path[:0]=[R,R+'/rerun/ntof',os.path.dirname(os.path.abspath(__file__))]
import ntof_reco; from ntof_tracking import wft_beam as wb
if os.environ.get('LIVE','1')=='1':
    import live_cm; f0=wb.reconstruct_subrun
    def f(cfg,*a,**k): live_cm.install_beam(wb,cfg); k['extra_meta']=dict(k.get('extra_meta') or {},live_cm=dict(nsig=live_cm.NSIG,ratio=live_cm.RATIO,low=live_cm.LOW,bridge=live_cm.GAP_BRIDGE)); return f0(cfg,*a,**k)
    wb.reconstruct_subrun=f
ntof_reco.main()
