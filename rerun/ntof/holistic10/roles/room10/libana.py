"""libana.py -- library G4LIB1231 (5e9 neutrons, .001-2 eV, new place) reduced in libred/: (1) tracked own-arm triggers per capture and per pulse, capsule and elsewhere, by time; (2) events with a second track in the same chamber,
with captrk's efficiency for digitised capture pairs (eff_sep.csv); -> lib_tracks.csv, lib_second.csv, libred_all_{ev,trk}.parquet. Trigger = scint_cal edges as captrk/capsel (25 draws)."""
import sys,os,glob,numpy as np,pandas as pd,uproot; W2='/media/ucla/work/ntof_pass2/'; ME=W2+'holistic10/room10/'; os.environ.setdefault('X17_SCINT_CAL','new'); C4=W2+'holistic4/captrk/'; from concurrent.futures import ProcessPoolExecutor
def one(x):
    j,f=x; os.chdir(C4); sys.path.insert(0,C4); from capsel import truth,SC
    b=ME+'libred/'+os.path.basename(f)[11:-8]; t=pd.read_parquet(b+'_events.parquet',columns=['event','vol','t_decay_ms']); e=uproot.open(f)['EventTree'].arrays(['eventID','neutron_E_eV','capture_proc','cap_x','cap_y','cap_z','al_primary_MeV'],library='pd').rename(columns={'eventID':'event'}); t=t.merge(e,on='event')
    s=lambda v:(v.decode() if isinstance(v,bytes) else str(v)).rstrip(chr(0)); t['proc']=[s(v) for v in t.capture_proc]; t=t.drop(columns='capture_proc'); t['ms']=19.65/np.sqrt(2*t.neutron_E_eV*1.602177e-19/1.674927e-27)*1e3
    open(b+'_n.txt','w').write('10000000'); n,T=truth(b,j); trk=pd.read_parquet(b+'_tracks.parquet'); trk=trk[trk.full&(trk.arm>=2)&(trk.tu.abs()<.5)&(trk.tv.abs()<.5)].copy(); trk['um']=trk.u+trk.tu*(35.1-trk.w); trk['vm']=trk.v+trk.tv*(35.1-trk.w); trk=trk[(trk.um.abs()<200)&(trk.vm.abs()<200)]
    q=-trk.gz/trk.pz; trk['x0']=trk.gx+q*trk.px; trk['y0']=trk.gy+q*trk.py; h=trk.sort_values('own_p',ascending=False).drop_duplicates(['event','arm'])[['event','arm','x0','y0','ke','ov','op']]
    T=T.merge(h,on=['event','arm'],how='left').merge(t,on='event',how='left',suffixes=('','_e')); T['f']=j; return T
if __name__=='__main__':
    F=sorted(glob.glob(ME+'eos/lib/*_t0.root'))
    with ProcessPoolExecutor(4) as X: L=list(X.map(one,list(enumerate(F)),chunksize=5))
    T=pd.concat(L,ignore_index=True); T.to_parquet(ME+'lib_truth.parquet'); print(len(F),len(T),T.columns.tolist())
