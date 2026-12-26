import pandas as pd,numpy as np
P='/media/ucla/work/ntof_pass2/stage2/run_145/stat090_0000/D/run_145_stat090_0000_260805_14H06_000_D'
e=set(int(x) for x in open('test_ev.txt').read().split()); z=np.load('scan_run_145_stat090_0000_260805_14H06_000_x.npz'); ms=dict(zip(z['ev'],z['ms']))
a=pd.read_parquet(P+'.parquet'); a=a[a.event_id.isin(e)]; b=pd.read_parquet('reco/test/live.parquet'); print(a.columns.tolist())
c=pd.read_parquet('/media/dylan/data/x17/sept26_prelim/stage1/candidates_run_145_stat090_0000.parquet',columns=['eventId','coinc_D']).set_index('eventId').coinc_D
for n,d in (('pass2',a),('live',b)):
    d['ms']=d.event_id.map(ms); d['w']=d.event_id.map(c); g=d.x_gate_ok&d.y_gate_ok if 'x_gate_ok' in d else d.x_ok&d.y_ok
    for l,m in (('early',d.ms<30),('late',d.ms>30)): print(n,l,'events',m.sum(),'both views good',(g&m).sum(),'with wall+plastic',(g&m&d.w).sum())
