"""station.py -- every particle crossing the plane L = 19.5 m, per 7e12 p, by energy and radius (r < 22 mm, 22-50 mm, 5-50 cm, 0.5-1.5 m), from the hall_g4 runs of December (sources > 1 keV, first 101 us), right number of primaries, neutrons scaled to the published file by their SOURCE energy. -> station_<tag>.csv"""
import sys,json; import numpy as np,pandas as pd; import prof_g4 as G; from make_s1 import EC,RT
tag=sys.argv[1] if len(sys.argv)>1 else 'ours_shielding'; src=json.load(open('/media/ucla/work/nTof_x17/gamma_flash/hall_g4/source/source_summary.json')); nrm=7/8.5*src['protons']/(src['n_files']*1e5); src=src['classes']; print('norm',nrm)
cl=['n0','n1','g1','a2','a3','a4','ag'] if tag=='ours_shielding' else ['a2','a3','a4','ag']; P,nev=G.load(tag,cl); Q=[]
for c,D in P:
    w=D['w'].astype(float)*src[c]['n_kept']/nev[c]*nrm
    if c[0]!='g' and c!='ag': w*=np.interp(np.log(np.maximum(D['srcE']*1e6,1e-3)),np.log(EC),RT)
    Q.append(pd.DataFrame(dict(pdg=D['pdg'],E=D['E'],r=np.hypot(D['x'],D['y'])*10,w=w,t=D['t'],up=D['uz']>0,dir=(D['gen']==0)&(D['fvol']<0))))
Q=pd.concat(Q); sp=Q.pdg.map({2112:'n',22:'gamma',2212:'p',11:'e-',-11:'e+',211:'pi+',-211:'pi-',13:'mu-',-13:'mu+'}).fillna('ion'); rb=[0,22,50,500,1500]; rows=[]
for s in('n','gamma','p','e-','e+','pi+','pi-','mu-','mu+','ion'):
    for k in range(-4,5):
        m=(sp==s)&(Q.E>=10.**k)&(Q.E<10.**(k+1)); 
        if not m.any(): continue
        d=dict(sp=s,E_MeV=f'1e{k}..1e{k+1}')
        for a,b in zip(rb[:-1],rb[1:]): q=m&(Q.r>=a)&(Q.r<b); d[f'r{a}-{b}']=Q.w[q].sum(); d[f'e{a}']=np.sqrt((Q.w[q]**2).sum())
        d['down_frac']=Q.w[m&~Q.up].sum()/Q.w[m].sum(); d['t50_ns']=np.median(Q.t[m]); rows.append(d)
R=pd.DataFrame(rows); R.to_csv(f'station_{tag}.csv',index=False); print(R.map(lambda v:v if isinstance(v,str) else f'{v:.2g}').to_string())
m=(sp=='n')&(Q.E>13.6)&~Q.dir&(Q.r>50)&(Q.r<500); print('scattered n > 13.6 MeV 5-50 cm per cm2',Q.w[m].sum()/(np.pi*(50**2-25)))
for s in('p','pi-','pi+','e-'): print(s,'inside r<22 mm',Q.w[(sp==s)&(Q.r<22)].sum(),'22-50',Q.w[(sp==s)&(Q.r>=22)&(Q.r<50)].sum())
