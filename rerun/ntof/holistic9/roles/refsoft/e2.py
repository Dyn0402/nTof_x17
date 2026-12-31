import numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as sc
W=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
G='DBAC'; rng=np.random.default_rng(11); BE=[1,1.75,2.5,3,5,7]
CL=('H','Al','Fe','Cu','Si','C','N','B478','rest')
def parts(s,per,sh=1.,win=(1,1)):
    x=np.load(f'../../holistic4/hard/mc_{s}.npz',allow_pickle=True); Z,kind,E0=x['Z'],x['kind'],x['E0']; ms=x['ms']+72.2985*19.5/np.sqrt(E0)*1e-3*(19.66/19.5-1); ok=(kind!=3)&(ms>1.008)&(ms<20.); c=np.full(len(Z),8)
    for i,z in enumerate((1,13,26,29,14,6,7)): c[(Z==z)&(kind==1)]=i
    c[kind==2]=7; O=np.zeros((9,len(BE)-1)); V=O.copy()
    for a in range(4):
        for b in(0,1):
            q=np.flatnonzero(ok&(x['arm']==a)&(x['p'][:,b]>.3)); e=x['p'][q,b].astype(float); w=x['w'][q]*np.where(kind[q]==1,LU[Z[q],np.minimum((e*2).astype(int),23)],1.)
            n=G[a]+str(b+1)
            for r in range(4):
                E=sc.plastic_MeV(sc.smear_mV(e,n,rng,period=per),n,period=per)[0]*sh; j=np.digitize(E,BE)-1; m=(j>=0)&(j<len(BE)-1); np.add.at(O,(c[q][m],j[m]),w[m]/4); np.add.at(V,(c[q][m],j[m]),w[m]**2/4)
    return O,V
if __name__=='__main__':
    for s,per in(('none','none'),('B4C','pre'),('3He','pre'),('E_none','none'),('E_3He','pre'),('E_nopb','none')):
        O,V=parts(s,per); print(s,'raw G4, no window/fibre factors'); print(pd.DataFrame(np.c_[O,O[:,3:].sum(1),np.sqrt(V[:,3:].sum(1))],index=CL,columns=['1-1.75','1.75-2.5','2.5-3','3-5','5-7','hard','+-']).round(1).T.to_string())
        if s in('none','3He'):
            for sh in(.975,1.025): print('  scale',sh,'hard',parts(s,per,sh)[0][:,3:].sum().round(1))
