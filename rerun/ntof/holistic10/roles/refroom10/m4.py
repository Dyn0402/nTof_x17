import numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as sc
C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'; M='/media/ucla/work/ntof_pass2/holistic10/refroom10/'; T=pd.read_csv(M+'lu114.csv')
def tab(c): L=np.ones((120,24)); w=T.pivot(index='Z',columns='lo',values=c).ffill(axis=1).clip(.1,8).fillna(1.); [L.__setitem__(z,w.loc[z].to_numpy()) for z in w.index]; return L
L2,L3=tab('w2'),tab('w3'); F=pd.read_csv(M+'folded.csv').set_index('Z'); G='DBAC'; NR=8
def run(f,per,seed=3):
    r=np.random.default_rng(seed); x=np.load(C+f); t=x['t']/1e6+72.2985e-3*19.5/np.sqrt(x['E0'])*(19.66/19.5-1); win=(t>1.008)&(t<20)&(x['kind']!=3); O=[]
    for a in range(4):
        for b in(0,1):
            q=np.flatnonzero(win&(x['arm']==a)&(x['p'][:,b]>.5)); e=x['p'][q,b].astype(float); n=G[a]+str(b+1); i=np.minimum((e*2).astype(int),23); Z=x['Z'][q]; cap=x['kind'][q]==1
            for _ in range(NR): E=sc.plastic_MeV(sc.smear_mV(e,n,r,period=per),n,period=per)[0]; k=(E>1)&(E<7)&((E<1.75)|(E>3)); O.append(pd.DataFrame(dict(Z=Z[k],hard=E[k]>3,t=t[q][k],w=x['w'][q][k]/NR,l2=np.where(cap,L2[Z,i],1.)[k],l3=np.where(cap,L3[Z,i],1.)[k])))
    return pd.concat(O)
D={(l,s):run(f,p) for l,s,f,p in(('old','3He','old_3He_219.npz','pre'),('new','3He','new_3He_141.npz','pre'),('old','none','old_none_368.npz','none'),('new','none','new_none_171.npz','none'),('new','B4C','new_B4C_224.npz','pre'),('new','E_none','new_E_none_42.npz','none'),('new','E_3He','new_E_3He_24.npz','pre'),('new','E_nopb','new_E_nopb_28.npz','none'))}
print('double ratio hard/soft new/old per element (3He+none), prediction 11.4.3/11.2.1')
for z in(13,14,26,29,6,7,19,20,25,11,17):
    def hs(l): d=pd.concat([D[l,'3He'],D[l,'none']]); d=d[d.Z==z]; h,s=d[d.hard],d[~d.hard]; e=lambda q:(q.w**2).sum()*NR/q.w.sum()**2; return h.w.sum()/s.w.sum(),(e(h)+e(s))**.5
    (a,ea),(b,eb)=hs('new'),hs('old'); print(z,'%.2f +- %.2f'%(a/b,a/b*np.hypot(ea,eb)),' predicted %.2f'%F.loc[z,'hs3/hs2'])
res={}
for s in('none','B4C','3He','E_none','E_3He','E_nopb'):
    d=D['new',s]; h=d[d.hard]; so=d[~d.hard]; res[s]=[(h.w).sum(),(h.w*h.l2).sum(),(h.w*h.l3).sum(),(so.w*so.l2).sum(),(so.w*so.l3).sum(),((h.w*h.l3)**2).sum()*NR,(h.w*h.l3)[h.Z==13].sum(),(h.w*h.l3)[h.Z==1].sum()]+[(h.w*h.l3)[(h.t>=a)&(h.t<b)].sum() for a,b in((1.008,3.6),(3.6,7),(7,20))]
R=pd.DataFrame(res,index=['hard no weight','hard w(11.2.1)','hard w(11.4.3)','soft w2','soft w3','var','Al','H','1-3.6','3.6-7','7-20']); print(R.round(1).to_string()); R.to_csv(M+'m4.csv')
data=dict(none=(273.68,495.6),B4C=(399.86,890.7),**{'3He':(1210.74,3072.5)})
for s,(h,so) in data.items():
    e='E_3He' if s=='3He' else 'E_none'; x=R[s]+R[e]; print(s,'hard G4: none %.1f, w2 %.1f, w3 %.1f +- %.1f'%(x.iloc[0],x.iloc[1],x.iloc[2],x['var']**.5),'data/G4 none %.2f w2 %.2f w3 %.2f'%tuple(h/x.iloc[:3]),'soft w2 %.2f w3 %.2f'%(so/x['soft w2'],so/x['soft w3']),'lead-free w3 %.2f'%(h/(R[s]+R['E_nopb'])['hard w(11.4.3)']),'times',x.iloc[8:].round(1).tolist())
