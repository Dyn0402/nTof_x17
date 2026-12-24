import json,re
from XRootD import client
fs=client.FileSystem('root://eospublic.cern.ch')
B='/eos/experiment/ntof/data/x17/july_beam/runs/run_145'
s,l=fs.dirlist(B+'/stat090_0000',1); print([(e.name,e.statinfo.size) for e in l])
for n in ['stat090_0000/n1081b_config.json','run_config.json']:
    f=client.File(); st,_=f.open('root://eospublic.cern.ch/'+B+'/'+n); print(st.message)
    if st.ok: d=f.read()[1]; open('cfg/run_145_'+n.replace('/','_'),'wb').write(d); print(len(d))
