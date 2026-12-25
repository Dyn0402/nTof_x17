"""Q2 data: horizontal and vertical residual of the track tangent against the line from the source, versus plastic energy; same fit as lever_sim.py.
Sample: pass-2 gated, single track of its arm, own arm coincident, production runs >= 84 excluding cosmic tags, A and C, t >= 25 ms."""
import pandas as pd,numpy as np,glob,json
from lever_sim import load,rob
cal=json.load(open('/media/dylan/data/x17/calorimetry/c1/calib_plastic_e.json'))['bars']; s68=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2
def err(x,n=60):
    R=np.random.default_rng(0); return np.std([s68(R.choice(x,len(x))) for _ in range(n)])
L=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/*.parquet')):
    c=pd.read_parquet(f,columns=['run','subrun','event_id','arm','track_id','n_trk','coinc_A','coinc_C','hw_A','hw_C','t_since_flash_ns','p1_amp_on','p2_amp_on','q_total','tan_raw_x','tan_raw_y']+[f'w{i}_amp_on' for i in range(1,9)],filters=[('arm','in',['A','C'])])
    c=c[(c.n_trk==1)&(c.t_since_flash_ns>=5e6)]; L.append(c)
D=pd.concat(L); print('runs',D.run.nunique(),len(D)); D=D[np.where(D.arm=='A',D.hw_A,D.hw_C).astype(bool)]
W=np.stack([D[f'w{i}_amp_on'].fillna(0) for i in range(1,9)],1); D['wmax']=(W[:,0::2]+W[:,1::2]).max(1); D['wg']=(W[:,0::2]+W[:,1::2]).argmax(1)
p1=D.p1_amp_on.fillna(0);p2=D.p2_amp_on.fillna(0)
m1=D.arm.map({'A':cal['PSSA1']['mv_per_mevee'],'C':cal['PSSC1']['mv_per_mevee']}).astype(float); m2=D.arm.map({'A':cal['PSSA2']['mv_per_mevee'],'C':cal['PSSC2']['mv_per_mevee']}).astype(float)
D['E1']=p1/m1; D['E2']=p2/m2; D['Epl']=D[['E1','E2']].max(axis=1); D['bar']=np.where(D.E1>=D.E2,1,2)
D=D.drop(columns=[f'w{i}_amp_on' for i in range(1,9)]+['p1_amp_on','p2_amp_on'])
T=pd.read_parquet('trk.parquet',columns=['run','subrun','event_id','arm','track_id','tag','x_local','y_local','tanx','tany','t_since_flash_ns','x_q_sum','y_q_sum','low_charge','b_box','cosmic','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y','nt'],filters=[('arm','in',['A','C']),('nt','==',1)])
T['ms']=(T.t_since_flash_ns/1e4).round(); D['ms']=(D.t_since_flash_ns/1e4).round(); D['run']=D.run.astype(str); print(T.run.iloc[0],D.run.iloc[0])
T['run']=T.run.astype(str).where(T.run.astype(str).str.startswith('run_'),'run_'+T.run.astype(str))
M=T.merge(D.drop(columns='t_since_flash_ns'),on=['run','subrun','event_id','arm','track_id','ms']); print('merged',len(M)); assert not M.cosmic.any() or print('cosmic',M.cosmic.sum())
M=M[(M.low_charge!=1)&(M.b_box!=1)]; M.to_parquet('trkscint.parquet')
