"""t6: what PVC jackets on every simulated cable would add: Cu captures in cable volumes (local thermal flux and position), scaled to Cl. Time split and hard/soft."""
from lib import *; import json
FA=pd.read_csv(H3+'xs/cap/factors.csv').set_index('Z'); k_=(.28*.43/35.45*33.5)/(.44/63.55*3.78); T=[1.0079,3.6,8,19.95]
print('Cl/Cu captures',k_,'per 1000 capt right: Cl soft,hard',FA.loc[17,['soft_right_per1e3','hard_right_per1e3']].tolist(),'Cu',FA.loc[29,['soft_right_per1e3','hard_right_per1e3']].tolist(),'Al',FA.loc[13,['soft_right_per1e3','hard_right_per1e3']].tolist())
for s in('npn','b4n','nph'):
    x=dict(np.load(H3+f'ref3/room2/full_{s}.npz',allow_pickle=True)); nm=x['names']; C=json.load(open(H3+f'ref3/room2/cap_{s}.json')); cab={k.split('|')[2] for k in C if 'cable' in k.split('|')[3]}; isc=np.array([n in cab for n in nm]); n=sum(v for k,v in C.items() if 'cable' in k.split('|')[3] and k.split('|')[1]=='29')
    q=isc[x['nm']]&(x['kind']==1)&(x['Z']==29); t=x['t']/1e6
    for w,(a,b),c in(('soft',(1,1.75),'soft_right_per1e3'),('hard',(3,7),'hard_right_per1e3')):
        m=q&(x['e']>a)&(x['e']<b); h=np.histogram(t[m],T,weights=x['w'][m])[0]; f=k_*FA.loc[17,c]/FA.loc[29,c]; print(s,'Cu captures in cables %.0f'%n,w,'Cu %.1f +- %.1f'%(h.sum(),(x['w'][m]**2).sum()**.5),'-> Cl',(h*f).round(1),'sum %.0f'%(h.sum()*f))
