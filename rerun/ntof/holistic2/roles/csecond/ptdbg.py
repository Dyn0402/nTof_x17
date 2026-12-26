"""ptdbg.py -- control of ptinj.py: the 100 recorded events of A themselves, waveforms from EOS, through the same reconstruction; and how much of the point's charge the cut-out holds"""
import os,sys; Qd='/media/ucla/work/ntof_pass2/holistic2/csecond/'; os.environ['CSBASE']=Qd+'runs/'; sys.path[:0]=[Qd,'/media/ucla/work/ntof_pass2/holistic/close']
from dgc2 import *; from blob import f3; import bench2_tags as BT; from wft import io as wio; from ntof_tracking import wft_beam as WB
sub,tags=BT.TAGS['run_116']; ov=DG.Overlay('A','run_116',sub,tags[0],n_max=1); st=ov.state(); init(BEAMB['A'],st,'A'); m=wio.strip_position_map(WB.beam_config('A','run_116',sub)); c=WB.beam_config('A','run_116',sub); PA=[m[c.MX17_FEU_X],m[c.MX17_FEU_Y]]; print('maps equal to the overlay state:',[np.nanmax(abs(PA[k]-st['pos_maps'][p])) for k,p in enumerate('xy')])
Z=np.load(O+'pt_A.npz'); W,nz=Z['W'],Z['noise']; S=pd.read_parquet(O+'pt_A.parquet'); print('W',W.shape); 
for i,r in S.head(14).iterrows():
    w=2 if abs(r.q-r.q_total2)<abs(r.q-r.q_total1) else 1; o=3-w; q=[]
    for k,p in enumerate('xy'): d=abs(PA[k]-r[f'{p}_p0{w}'])<4; q.append((round(float(np.clip(W[i][k][d],0,None).max())),round(float(nz[i][k][d].mean()),1),round(float(np.clip(W[i][k][abs(PA[k]-r[f"{p}_p0{o}"])<4],0,None).max()))))
    f=[r.f1,r.f2][w-1]; fy=int(r.x_ftst); g=None
    for d in (-4,2):
        x=DG.reco_event(3,{'x':W[i][0],'y':W[i][1]},dict(x=int(r.x_ftst),y=int(r.x_ftst)-d)); G=good(x['cand']) if x else []; g=(g or [])+[(len(G),[round(min(f3(a['q_profile'])[0],f3(b['q_profile'])[0]),2) for a,b in G],[round(a['p0']-r[f'x_p0{w}'],1) for a,b in G])]
    print(i,'f stored %.2f'%f,'s %.0f'%r.s,'point peak/noise/electron peak x,y',q,'reco (phase -4 | +2)',g,flush=True)
