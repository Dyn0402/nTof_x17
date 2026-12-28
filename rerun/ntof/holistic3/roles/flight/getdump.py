"""getdump.py N -- phase-4 FLUKA dumps toward EAR2 (EOS, 4.5.1), concatenated raw -> dump.raw"""
import sys
from XRootD import client
R='root://eospublic.cern.ch/';B='/eos/experiment/ntof/simul/phase4/data_fluka_4.5.1/';n=0
with open('dump.raw','wb') as o:
    for i in range(int(sys.argv[1])):
        f=client.File();st,_=f.open(f'{R}{B}{i//100:02d}___/{i:04d}/EAR2.bin')
        if not st.ok: continue
        st,d=f.read()
        if not st.ok: continue
        n+=1;o.write(d[:len(d)//40*40])
print(n)
