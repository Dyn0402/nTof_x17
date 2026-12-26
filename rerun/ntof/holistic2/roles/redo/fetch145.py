"""fetch145.py -- the n_TOF slims of run_145 from EOS (read only) for scintillators.py / chamber_b.py. Run with ~/.venvs/xrd/bin/python. -> $BIG/runs/run_145/<sub>/ntof_hits/"""
import os; from XRootD import client; B='/media/dylan/data/x17/holistic2/redo/runs/run_145/'; E='/eos/experiment/ntof/data/x17/july_beam/runs/run_145/'; fs=client.FileSystem('root://eospublic.cern.ch')
for s in ('stat090_0000','stat090_0001','stat090_0002'):
    st,l=fs.dirlist(E+s+'/ntof_hits',2); print(s,st.message.strip(),[(x.name,x.statinfo.size if x.statinfo else None) for x in l or []]); os.makedirs(B+s+'/ntof_hits',exist_ok=True); p=client.CopyProcess()
    for x in l or []:
        if x.name.startswith('ntof_hits_') and x.name.endswith('.root'): p.add_job('root://eospublic.cern.ch/'+E+s+'/ntof_hits/'+x.name,B+s+'/ntof_hits/'+x.name,force=True)
    p.prepare(); r=p.run(); print(r[0].message.strip())
