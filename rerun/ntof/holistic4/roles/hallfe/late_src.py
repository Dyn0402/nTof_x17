"""late_src.py -- pulses later than 1.008 ms made by photons and neutrons that leave the floor (room runs rg, bg, rn), by source kind and time; and the late hard photons in the phase-space table S2 -> late_src.csv"""
import numpy as np,pandas as pd,sys
H4='/media/ucla/work/ntof_pass2/holistic4/'; R=[]
for s in('rg','bg','bg_he','E_none','E_3He','E_nopb'):
    x=dict(np.load(H4+f'hard/mc_{s}.npz',allow_pickle=True)); m=(x['ms']>1.0079)&(x['ms']<19.95); p=x['p']; h=((p>3)&(p<7)); so=((p>1)&(p<1.75))
    for k in(0,1,2,3):
        q=m&(x['kind']==k)
        if q.any(): c=h[q].sum(1); R.append(dict(src=s,kind='prompt capture inelastic decay'.split()[k],soft=(x['w'][q]*so[q].sum(1)).sum(),hard=(x['w'][q]*c).sum(),e=((x['w'][q]*c)**2).sum()**.5,n=c.sum(),n_primary=len(set(zip(x['job'][q][c>0],x['ev'][q][c>0])))))
    c=h.sum(1)*m; print(s,'t of hard',np.round(np.percentile(np.repeat(x['ms'],c.astype(int)),[5,25,50,75,95]),2) if c.sum() else '', 'w',np.unique(x['w'].round(4))[:5],'arms DBAC',[round((x['w']*c*(x['arm']==a)).sum(),2) for a in range(4)])
    if s=='E_none':
        q=m&(c>0); print(pd.Series(x['w'][q]*c[q]).groupby(x['Z'][q]).sum().round(1).to_dict(),'E0',np.percentile(x['E0'][q],[5,50,95]))
R=pd.DataFrame(R); R.to_csv('late_src.csv',index=False); print(R.round(2).to_string())
s=np.load('/media/ucla/work/ntof_pass2/holistic3/room/src/S2_rest.npy'); q=(s['pdg']==22)&(s['t']>1e6)&(s['E']>2); 
for r in s[q]: print({k:round(float(r[k]),3) for k in('x','y','ux','uy','uz','E','t','w')},r['cls'])
