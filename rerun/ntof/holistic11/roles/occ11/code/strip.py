"""strip.py -- charge against time, 1-7 us: deposition profile D(t) of the bare strip of chamber A (224709, 3He; five fit variants) x flash charge of chamber A (3.2e7 primary electrons per 7e12 p, flash10) against the hall simulation (room10 gas10.csv, "36Ar"(n,a) subtracted). -> strip_anchor.csv"""
from occlib import *; import json
S='/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/strip_waveform/results/'; Q=3.2e7
V=['uniform_gamma','uniform_self_gamma','rho4_self_gamma','dsplit_self_gamma','uniform_gamma_max530','rho4_gamma_max530']
g=pd.read_csv(H+'holistic10/room10/gas10.csv'); g['kind']=g.kind.astype(int); k=10**(np.arange(13)/8)
def sim(s,arms):
    x=g[(g.set==s)&g.arm.astype(int).isin(arms)]; f=lambda K:x[x.kind==K].groupby('tb').keV_per_pulse.sum().reindex(range(13),fill_value=0.)
    return (f(-1)-f(-3)).to_numpy()/len(arms)*1e3/26.
def D(v,lo,hi):
    d=json.load(open(S+f'shape_fit_{v}.json')); e=np.array(d['d_edges_rel_tref'])/1e3+.065; w=np.array(d['D_weights_0'])/np.sum(d['D_weights_0']); return sum(w[j]*max(0,min(e[j+1],hi)-max(e[j],lo))/(e[j+1]-e[j]) for j in range(len(w)))
h=json.load(open(S+'hits.json'))['in_block']['535-550']; R=[]
a,c,all4=[sim('3He',x)+sim('E_3He',x) for x in([2],[3],[0,1,2,3])]; n=sim('none',[0,1,2,3])+sim('E_none',[0,1,2,3])
for i in range(1,8):
    lo,hi=1e0*10**((i-1)/8),10**(i/8); T=hi-lo; d=np.array([D(v,lo,hi) for v in V])/T*Q
    p=sum(q*max(0,min(u,hi)-max(l,lo)) for l,u,q in zip(h['t_lo_us'],h['t_hi_us'],h['charge_frac_of_A_per_us']))/T*Q
    R.append(dict(t0=lo,t1=hi,sim_A=a[i]/T,sim_mean=all4[i]/T,sim_none=n[i]/T,meas_med=np.median(d),meas_min=d.min(),meas_max=d.max(),pulses_only=p,F=np.median(d)/(a[i]/T)))
R=pd.DataFrame(R); R.to_csv('../strip_anchor.csv',index=False); print('electrons per us per chamber'); print(R.to_string(float_format=lambda x:f'{x:.3g}')); print('first us: sim A %.3g  mean %.3g'%(a[0],all4[0]))
