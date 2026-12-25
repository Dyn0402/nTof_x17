"""budget.py [tag=file_prefix ...] -- neutrons per nominal pulse (5.33e6 at 1 meV-2 eV): first interaction in the capsule, scattered out, captures, and the 1/v-equivalent thermal fluence in walls and plastics (from their hydrogen captures) -> budget.csv"""
import sys,glob,numpy as np,pandas as pd
O=[]
for a in sys.argv[1:]:
    k,p=a.split('='); fs=sorted(glob.glob(p+'_tally.csv')); n=sum(int(open(f.replace('_tally.csv','_n.txt')).read()) for f in fs); c=pd.concat([pd.read_csv(f,keep_default_na=False) for f in fs]); W=5.33e6/n; S=lambda m:c[m].n.sum()
    cap=c.vol.str.startswith('He3'); fc=c.first_vol=='He3Cap_CFRP'; fa=c.first_vol=='He3Cap_Al'; o=dict(sample=k,n=n)
    for nm,m in dict(first_in_CFRP=fc,first_in_Al=fa,scattered_out=(fc|fa)&~cap,he3=c.vol=='He3Gas',cap_Al=(c.vol=='He3Cap_Al')&(c.proc=='nCapture'),cap_CFRP=(c.vol=='He3Cap_CFRP')&(c.proc=='nCapture'),wall=(c.vol=='PlasticScint')&(c.proc=='nCapture'),plastic=c.vol.isin(['BackScintL','BackScintR'])&(c.proc=='nCapture'),liquid=c.vol.str.startswith('LiqScint')&(c.proc=='nCapture'),metal=(c.vol.str.startswith('Mech')|c.vol.isin(['SupportPlate_Al','GasFrame_Al']))&(c.proc=='nCapture'),escaped=c.proc=='escaped').items(): s=S(m); o[nm]=s*W; o['e_'+nm]=s**.5*W
    H=5.23e22*.3326e-24; o['fluence_wall']=o['wall']/(H*4*16*2.5*50*.3); o['fluence_plastic']=o['plastic']/(H*8*20*30*2); O.append(o)
O=pd.DataFrame(O); O.to_csv('budget.csv',index=False); print(O[[c for c in O if not c.startswith('e_')]].round(1).T.to_string())
