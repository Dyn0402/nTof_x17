"""s6.py -- small-signal scale k [digitiser mV per MeV of light] in production from the gamma lines through the tube law, and test of the lines' own ratios. -> kprod.csv"""
from s5 import *; st=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/stage1.csv'); GB=dict(A1=1.035,A2=.99,B1=1.005,B2=1.0225,C1=1.1033,C2=1.01,D1=.9875,D2=1.0225); SP=pd.read_csv('../spec/plastic_new.csv').set_index('bar')
GS={'Cs 0.48':(.45,.03),'Y 0.70':(.7,.03),'Y 1.61':(1.6,.02),'H 1.99':(1.95,.02)}; cr=pd.read_csv('closure_runs.csv'); cr=cr[cr.w==1.].set_index(['bar','run']); O=[]
from scipy.optimize import brentq
for b in BARS:
    k1={n:st[(st.bar==b)&(st['sample']==n)].k.iloc[0] for n in GS}; r={}
    for n,(E,s) in GS.items(): r[n]=brentq(lambda k:law(k*E,b,VP[b],'F')/E-k1[n],5,300)      # linear k that this line asks for
    w=np.array([1/s**2 for _,s in GS.values()]); k=np.exp((w*np.log(list(r.values()))).sum()/w.sum()); O.append(dict(bar=b,k=k,**{n:v/k for n,v in r.items()},k_spec=SP.k[b],**{f'mV{E}/spec':law(k*E,b,VP[b],'F')/SP[f'mV_{E}'][b] for E in(1,2,3,4,5,6,7,8)},drop8=law(k*8,b,VP[b],'F')/(k*8),kE_mV1200=k/cr.gain[b,224570]))
O=pd.DataFrame(O); O.to_csv('kprod.csv',index=False); pd.set_option('display.width',250); print(O.round(3).to_string(index=False)); print(O.mean(numeric_only=True).round(3).to_dict())
