"""fetch.py <kind: small|steps> <eos subdir> <local dir> <regex> [prefix] -- copy from EOS with xrootd"""
import sys,re,os
from XRootD import client
kind,sub,loc,rx=sys.argv[1:5]; pre=sys.argv[5] if len(sys.argv)>5 else ''
R='root://eospublic.cern.ch'; E='/eos/experiment/ntof/data/x17/full_sim/geant2_1226/'+sub; st,l=client.FileSystem(R).dirlist(E,2); assert st.ok,st.message
P=client.CopyProcess(parallel=4) if False else client.CopyProcess(); n=0; os.makedirs(loc,exist_ok=True)
for f in l:
    if re.search(rx,f.name) and (('_steps' in f.name)==(kind=='steps')):
        t=os.path.join(os.path.abspath(loc),pre+f.name)
        if os.path.exists(t) and os.path.getsize(t)==f.statinfo.size: continue
        P.add_job(R+'/'+E+'/'+f.name,t,force=True); n+=1
P.prepare(); s,r=P.run(); print(sub,n,'files',s.ok,s.message,'bad',[x for x in r if not x['status'].ok][:3]); sys.exit(not s.ok)
