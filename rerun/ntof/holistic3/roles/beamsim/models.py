"""models.py -- EAR2 fast flux from n_TOF's Geant4 simulations of the same target (six physics lists, 20,000 p per run) relative to the published file: spectrum in the 5 deg cone x the optical acceptance of the FLUKA dump. -> models.csv"""
import sys,glob,os; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/media/ucla/work/ntof_pass2/holistic2/yield']
import numpy as np,pandas as pd,flux_compare as X; from ear2_beam.optical_transport import DT; from fold import shapes
W=X.W; os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield'); S=shapes(); os.chdir(W); OM=2*np.pi*(1-.9961947); B=[(1e-3,.1),(.1,1e5),(1e5,1.36e7),(1.36e7,2e7),(2e7,3e7),(3e7,5e7),(5e7,1e8),(1e8,2e8),(2e8,1e9)]; rows=[]
def add(nm,fs,npr):
    d=np.concatenate([np.fromfile(f,DT) for f in fs]); g=d[d['ij']==7]; d=d[d['ij']==8]; E=d['E']*1e9; L0=18.132; w=d['w']*np.pi*.0109**2/(L0-d['y']/100)**2/OM*7e12/(npr*len(fs)); r=dict(model=nm,runs=len(fs),y_cm=float(np.median(d['y'])),photons_per_proton=g['w'].sum()/npr/len(fs))
    f=X.F['published file']
    for lo,hi in B: m=(X.ec>=lo)&(X.ec<hi); q=(E>=lo)&(E<hi); a=w[q].sum(); r[f'{lo:.3g}-{hi:.3g}']=a/(f*X.dl)[m].sum()
    s=np.interp(E/1e6,*S['TALYS-1.6'],left=0,right=S['TALYS-1.6'][1][-1]); sg=np.interp(X.ec/1e6,*S['TALYS-1.6'],left=0,right=S['TALYS-1.6'][1][-1]); r['12B fold']=(w*s).sum()/(f*sg*X.dl).sum(); r['err']=np.sqrt(((w*s)**2).sum())/(f*sg*X.dl).sum(); rows.append(r)
add('FLUKA 4.5.1',sorted(glob.glob('/media/ucla/work/nTof_x17/gamma_flash/fluka/ph4/*EAR2.bin')),1e5)
for m in('FLUKA_HP','FTFP_BERT_HP','QGSP_BERT_HP','QGSP_BIC_HP','QGSP_INCLXX_HP'):
    fs=[f for f in sorted(glob.glob(f'in/phase4/{m}/*.bin')) if os.path.getsize(f)>50000]
    if fs: add('Geant4 '+m,fs,2e4)
R=pd.DataFrame(rows).set_index('model'); FB=pd.read_csv('flux_bands.csv').set_index('version'); opt=FB.loc['dump 4.5.1 optical (ours)','fold TALYS-1.6']/FB.loc['published file','fold TALYS-1.6']; R['12B fold, optics']=R['12B fold']*opt/R['12B fold'].iloc[0]  # upstream apertures: loss taken from the FLUKA dump
R.to_csv('models.csv'); print(R.T.map(lambda v:f'{v:.3g}').to_string())
