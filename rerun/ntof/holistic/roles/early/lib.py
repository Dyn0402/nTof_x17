import numpy as np,glob,os,sys
D='/media/ucla/work/ntof_pass2/holistic/early/'; sys.path.insert(0,D+'../yields')
G={'none':[224345,224347,224349,224353],'Marex':[224367],'Marex2':[224401,224406],'B4C':[224450,224451,224452,224453,224454],'3He':[224456,224457,224462,224464,224467],'Pb a':[224470],'Pb b':[224473,224474],'3He prod':[224570,224640,224700],'3He 19Jul':[224510,224520]}
def E_of_t(ms): return 5.2270e-9*(19.5/(ms*1e-3))**2
def load(rs):
    P=[];H={};Q=np.zeros(2)
    for r in rs:
        f=f'{D}d/e_{r}.npz'
        if not os.path.exists(f): continue
        z=np.load(f); b=z['bunches']; q=b[:,1]/7e12; Q+=[q[q<5.5/7].sum(),q[q>=5.5/7].sum()]; p=z['P']; P.append(p[np.isin(p['bunch'],b[q>.1,0])])
        for k in z.files:
            if k[:2]=='H_': H[k[2:]]=H.get(k[2:],0)+z[k].astype(float)
        TE,AE=z['TE'],z['AE']
    return np.concatenate(P),H,Q,TE,AE
