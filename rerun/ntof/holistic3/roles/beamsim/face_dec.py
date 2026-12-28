"""face_dec.py -- leakage through the steel body of the second collimator, from the December hall_g4 runs whose source covers the whole face (classes n0-n4, g0, g1; rdisk = radius at the collimator entrance): particles at 19.5 m, 5-150 cm, per 7e12 p, from rays inside and outside the 3.5 cm entrance bore. -> face_dec.csv"""
import json,numpy as np,pandas as pd,prof_g4 as G; from make_s1 import EC,RT
s=json.load(open('/media/ucla/work/nTof_x17/gamma_flash/hall_g4/source/source_summary.json')); nrm=7/8.5*s['protons']/(s['n_files']*1e5); s=s['classes']; rows=[]
for c in('n0','n1','n2','n3','n4','g0','g1'):
    try: P,nev=G.load('ours_shielding',[c])
    except Exception as e: print(c,'not loaded',e); continue
    for _,D in P:
        w=D['w'].astype(float)*s[c]['n_kept']/nev[c]*nrm
        if c[0]=='n': w*=np.interp(np.log(np.maximum(D['srcE']*1e6,1e-3)),np.log(EC),RT)
        r=np.hypot(D['x'],D['y']); out=(r>5)&(r<150); one=s[c]['by_annulus']; face=(one['ann_4_8']+one['ann_8_16'])*nrm/(s[c]['n_kept']*2/3)
        for nm,q in(('n >10 MeV',(D['pdg']==2112)&(D['E']>10)),('n <10 MeV',(D['pdg']==2112)&(D['E']<=10)),('photon',D['pdg']==22)):
            a=out&q&(D['rdisk']<=3.5); b=out&q&(D['rdisk']>3.5); rows.append(dict(source=c,events=nev[c],particle=nm,bore=w[a].sum(),face=w[b].sum(),face_err=np.sqrt((w[b]**2).sum()),n_face=int(b.sum()),weight_scale_face=face))
R=pd.DataFrame(rows); R.to_csv('face_dec.csv',index=False); print(R.map(lambda v:v if isinstance(v,str) else f'{v:.3g}').to_string()); print(R.groupby('particle')[['bore','face']].sum())
