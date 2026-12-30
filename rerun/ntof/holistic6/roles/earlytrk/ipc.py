"""ipc.py -- tracked own triggers from internal pairs of the Al lines, per 1e5 captures, against the photon sample -> ipc.csv"""
import sys; sys.path.insert(0,'.'); from simcap import *
from sept26_prelim_analysis.ipc_born import alpha_pair as al
S='../../holistic6/earlytrk/sim/'; O=[]; PH=pd.read_csv('simcap.csv').query("sample=='Al capture'").set_index('arm')
for t,k,W,I in (('m772','M1',7.724,.302),('e620','E1',6.2,.039)):
    N,T,e=load(S+t+'_arms.parquet')
    for a,i in (('A',2),('C',3)): n=len(e[e.arm==i].drop_duplicates(['job','seed','event']))/NS; f=n/N*al(k,W)*I*1e5; O.append((t,a,N,n,al(k,W)*1e3,f,f/PH.tracked[a],f*(max(n,1)**-.5)/PH.tracked[a]))
O=pd.DataFrame(O,columns='line arm pairs tracked alpha_e3 per1e5 rel erel'.split()); O.to_csv('../../holistic6/earlytrk/ipc.csv',index=False); print(O.round(4).to_string()); print(O.groupby('arm').rel.sum())
