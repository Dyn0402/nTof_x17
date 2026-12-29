"""iso_xs.py -- xs's typed isotope cross sections and abundances against the NIST neutron table (absorption at 2200 m/s) -> iso_xs.csv"""
import re,sys,pandas as pd; src=open('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra.py').read(); ns={}; exec('ISO='+src.split('ISO=')[1].split('\nhist=')[0],ns)
SY={1:'H',5:'B',6:'C',7:'N',13:'Al',14:'Si',17:'Cl',19:'K',24:'Cr',25:'Mn',26:'Fe',28:'Ni',29:'Cu'}
t=open('dl_pgaa/nl_al.html',errors='ignore').read(); rows=[[re.sub(r'<[^>]+>|&nbsp;|\s','',c) for c in re.findall(r'<t[dh][^>]*>(.*?)(?=<t[dh]|</tr>|$)',r,re.S)] for r in re.findall(r'<tr.*?</tr>',t,re.S)]
D={r[0]:r for r in rows if len(r)>=6}; print(D.get('Al'),D.get('56Fe')); O=[]; f=lambda s:float(re.match(r'[-\d.]+',s.replace(',','')).group())
for z,sy in SY.items():
    tot=0
    for a,ab,s,q in ns['ISO'][z]:
        r=D.get(f'{a}{sy}') or D.get(sy)
        if not r: continue
        O.append(dict(iso=f'{a}{sy}',ab_xs=ab,ab_nist=r[1],sig_xs=s,sig_nist=r[-1])); tot+=ab*s/100
    if sy in D: O.append(dict(iso=sy+' (sum)',sig_xs=round(tot,4),sig_nist=D[sy][-1]))
O=pd.DataFrame(O); O.to_csv('iso_xs.csv',index=False); print(O.to_string())
