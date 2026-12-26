"""red.py -- slim inputs of the light fit. -> red/singles.npz: plastic singles per run, time slice, bar (1 mV bins to 1000 mV, 36 sub-runs of trigger/pulses, >= 20 mV);
red/cand.parquet: wall x plastic candidates (cand2, no DREAM condition) at 1.2-79 ms with plastic >= 20 mV in either bar; red/cosm.parquet: the same from beam-off run_149."""
import glob,numpy as np,pandas as pd,os
H='/media/ucla/work/ntof_pass2/holistic/'; SC=['s0','s1','s2','s3']; TB=np.array([1.2,3,5,8,12,20,30,40,78.]); E=np.arange(0,1001.)
if __name__=='__main__':
    fs=[f for f in sorted(glob.glob(H+'trigger/pulses/run_*.parquet')) if 'bunches' not in f]; X=np.zeros((len(fs),8,8,1000),'f4'); M=[]
    for i,f in enumerate(fs):
        d=pd.read_parquet(f,columns=['bunch','det','detn','t_ns','mV'],filters=[('det','>=',4)]); B=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=d[d.bunch.isin(B.bunch)]
        X[i]=np.histogramdd(np.stack([(d.det-4)*2+d.detn-1,d.t_ns/1e6,d.mV],1),bins=(np.arange(9)-.5,TB,E))[0]; M.append((int(os.path.basename(f).split('_')[1]),B.intensity_e10.sum()/700.,len(B)))
    np.savez_compressed('red/singles.npz',X=X,meta=np.array(M),TB=TB,E=E); C=[]
    for f in sorted(glob.glob(H+'scint/cand2/*.parquet')):
        c=pd.read_parquet(f,columns=SC+['p1','p2','arm','t','ppp','run','dend','bunch'],filters=[('t','>',1.2)]); C.append(c[(c[['p1','p2']].max(axis=1)>=20)&(c[SC].max(axis=1)>=10)])
    C=pd.concat(C); 
    for k in SC+['p1','p2','t','ppp','dend']: C[k]=C[k].astype('f4')
    C.to_parquet('red/cand.parquet',index=False); print(len(C),C[C.t>40].groupby('arm').size())
    O=[];nb=0
    for f in sorted(glob.glob(H+'scint/cosmics_*.parquet')): c=pd.read_parquet(f); nb+=c.nb.iloc[0]; O.append(c[(c[['p1','p2']].max(axis=1)>=20)&(c[SC].max(axis=1)>=10)])
    O=pd.concat(O); O['ms_total']=nb*78.1; O.to_parquet('red/cosm.parquet',index=False); print(len(O),nb,np.array(M).round(1).tolist())
