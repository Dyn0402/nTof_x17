"""cc2.py -- ref4b's estimator (|px|<40 minus side band) with changed inputs: early efficiency on/off, corner fakes, in-time only; parasitic 5-8 ms, both 8-12 ms -> cc2.csv"""
import numpy as np,pandas as pd; src=open('caps.py').read().split("if __name__")[0]; O=[]
V={'as ref4b':src,'no early efficiency':src.replace("np.where(t<20,1/look(e,'lo','eff',t),1.)","np.ones(len(t))"),'corner fakes out':src.replace("'point_like','low","'point_like','corner_fake','low").replace("~d.point_like&","~d.point_like&~d.corner_fake&"),'|arrival|<120 ns':src.replace("~d.point_like&","~d.point_like&(d.t_arr_ns.abs()<120)&"),'efficiency +5 %':src.replace("1/look(e,'lo','eff',t)","1/1.05/look(e,'lo','eff',t)"),'efficiency -5 %':src.replace("1/look(e,'lo','eff',t)","1/.95/look(e,'lo','eff',t)")}
for k,s in V.items():
    ns={}; exec(s,ns); o={'variant':k}
    for a in 'AC':
        p=ns['res'](('par',),0)[a]; b=ns['res'](('ded','par'),0)[a]; o.update({a+' 5-8 par':p[0][2:4].sum(),a+' late 5-8':p[2][2:4].sum(),a+' 8-12 both':b[0][4:6].sum(),a+' late 8-12':b[2][4:6].sum(),a+' 8-12 par':p[0][4:6].sum()})
    O.append(o)
O=pd.DataFrame(O); O.to_csv('../photons/cc2.csv',index=False); print(O.round(3).to_string())
