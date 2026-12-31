"""pairs.py -- old against new description, same records: difference of totals with paired error"""
import sys; sys.path.insert(0,'../flashbeam'); import numpy as np,uproot
import red9
def R(tag,W=red9.W):
    r=uproot.open(W+tag+'_t0.root'); run=r['FlashRun'].arrays(library='np'); a,b,n=int(run['ps_first'][0]),int(run['ps_last'][0]),int(run['nEvents'][0]); e=r['FlashEvt'].arrays(['drift','ps_rec','ps_w'],library='np')
    x=np.zeros(b-a); np.add.at(x,e['ps_rec']-a,e['drift'].mean(1)*e['ps_w']*(b-a)/n*.5/26*.86/1e6); return x
g=lambda *t:np.mean([R(k) for k in t],0)
P={'he B1 (n>5) new-old':(g('he_new_B1'),g('he_old_B1')),'he N (n<5) new-old':(g('he_new_N.1','he_new_N.2','he_new_N.3'),g('he_old_N.1','he_old_N.2')),'he G new-old':(g('he_new_G.1'),g('he_old_G.1')),'b4c B1 new-old':(g('b4c_new_B1'),g('b4c_old_B1'))}
D=0;V=0
for k,(a,b) in P.items():
    d=a-b; print(k,'%.2f - %.2f = %+.2f +- %.2f'%(a.sum(),b.sum(),d.sum(),np.sqrt((d**2).sum())))
    if k[:2]=='he': D+=d.sum(); V+=(d**2).sum()
print('he beam total new-old %+.2f +- %.2f of 13.3 = %+.0f +- %.0f %%'%(D,V**.5,100*D/13.3,100*V**.5/13.3))
