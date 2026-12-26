"""emudata.py [emulator] -- the data (r4 tracks, >= 40 ms, runs >= 84; ref_yield's table) fitted with the smooth model: tracks alone, and with ref_yield's arm rates; width fixed or free.  Closure of the joint fit: pseudo-data tracks (files 18-29) + arm rates computed at the truth. -> emudata_<emulator>.csv"""
from emufit import *; import copy
nm=sys.argv[1] if len(sys.argv)>1 else 'half'; Z=dict(np.load(f'cache/emu_{nm}.npz')); dat=pickle.load(open('cache/dat.pkl','rb')); R=Rate(); O=[]
def go(n,d,**k): z=fitE(Z,d,**k); O.append(dict(name=n,**z)); line(n,z)
for n,k in (('DATA tracks, width free',{}),('DATA tracks, width 1',dict(wid=1.)),('DATA tracks, width 1.2',dict(wid=1.2)),('DATA tracks A C D, width 1',dict(wid=1.,arms='ACD')),('DATA tracks + arm rates, width 1',dict(wid=1.,rate=R)),('DATA tracks + arm rates, width 1.2',dict(wid=1.2,rate=R)),('DATA tracks + arm rates, width free',dict(rate=R))): go(n,dat,**k)
if nm=='half':
    for w in (1.,1.2):
        q=(C0['x'],C0['z'],C0['ax'],C0['az'],C0['x']+10.9,C0['z']+7.); R2=copy.copy(R); R.wid=w; N=R.N(q); R2.Y={a:R.Y[a]/N[a]*1000 for a in 'ABCD'}; R.wid=1.; d=pseudo('p10',range(18,30),(10.9,7.),w,281)
        for n,wf in (('1',1.),('free',None)): go(f'CLOSURE tracks + rates, true width {w}, fitted width {n}',d,wid=wf,rate=R2)
pd.DataFrame(O).to_csv(f'emudata_{nm}.csv',index=False)
