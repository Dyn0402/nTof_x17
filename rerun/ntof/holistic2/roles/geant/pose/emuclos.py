"""emuclos.py -- closure with the largest independent pseudo-data (12e6 decays) and with statistical errors only (sysf 0.2: the pseudo-data hold no systematic shifts). Two halves swapped when emu_half2 (model from files 12-29) exists. -> emuclos.csv"""
from emufit import *; O=[]; H=[('half',range(18,30))]+([('half2',range(0,12))] if os.path.exists('cache/emu_half2.npz') else []) if (os:=__import__('os')) else 0
for h,(nm,fl) in enumerate(H):
    Z=dict(np.load(f'cache/emu_{nm}.npz'))
    for J,src,w in (((10.9,7.),'p10',1.),((10.9,7.),'p10',1.2),((10.,4.5),'p10',1.),((12.,6.),'p10',1.),((6.,0.),'p6',1.)):
        d=pseudo(src,fl if src=='p10' else None,J,w,271+h)
        for sf in (.2,1.):
            for n,wf in (('free',None),('fixed 1',1.)): z=fitE(Z,d,wf,sysf=sf); O.append(dict(true_dx=J[0],true_dz=J[1],true_wid=w,half=nm,fit=n,sysf=sf,**z)); line(f'{nm} true {J} w {w}, errors x{sf}, width {n}',z)
pd.DataFrame(O).to_csv('emuclos.csv',index=False)
