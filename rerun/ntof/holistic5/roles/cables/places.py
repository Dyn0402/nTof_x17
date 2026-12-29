"""places.py -- hard and soft pulses, wall share, second arm, per 1000 chlorine captures from each place (cascade runs sim/*, full room) -> places.csv. meas/smearing of holistic4/metal/anas.py."""
import sys,os,re; H=os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode=True; os.chdir('/media/ucla/work/ntof_pass2/holistic4/metal'); sys.path.insert(0,'.')
import anas,numpy as np,pandas as pd,uproot; os.chdir(H)
O=[]
for f in sorted(os.listdir('sim')):
    if not f.endswith('_tally.csv') or f.startswith('t0'): continue
    t=f[:-10]; n=int(re.search(r'Run Summary.*events (\d+)',open(f'logs/{t}.log').read()).group(1)); a=uproot.open(f'sim/{t}_clu.root')['clu'].arrays(['ev','p','g','arm','t','kind','Z'],library='np')
    a['t']=np.full(len(a['t']),5e6)+a['t']; o=np.lexsort((a['t'],a['ev'])); a={k:v[o] for k,v in a.items()}; a['kind']=np.zeros(len(a['ev']),int)
    R,R2=anas.meas(a,1.,np.zeros(len(a['ev']),int)); g=lambda k:R[0,k]; e=lambda k:R2[0,k]**.5; h=g('hard')
    O.append(dict(run=t,n=n,hard=1e3*h/n,e_hard=1e3*e('hard')/n,soft_hard=g('soft')/h,P=g('p6')/g('s6'),eP=e('p6')/g('s6'),same=100*g('same')/h,esame=100*e('same')/h,other=100*g('oth')/h,eother=100*e('oth')/h))
O=pd.DataFrame(O); O.to_csv('places.csv',index=False); print(O.round(3).to_string())
