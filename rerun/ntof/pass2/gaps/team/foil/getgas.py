import sys
from XRootD import client
from XRootD.client.flags import DirListFlags
u='root://eospublic.cern.ch'; fs=client.FileSystem(u)
for d in ('/eos/experiment/ntof/data/x17/july_beam/slow_control/gas_flow','/eos/experiment/ntof/data/x17/july_beam/slow_control'):
    s,l=fs.dirlist(d,DirListFlags.STAT); print(d,s.ok,[(e.name,e.statinfo.size) for e in l][:60] if l else s.message)
    if d.endswith('gas_flow') and l:
        cp=client.CopyProcess()
        for e in l:
            if e.name.endswith('.csv'): cp.add_job(f'{u}/{d}/{e.name}','/media/ucla/work/ntof_pass2/gaps/team/foil/env/'+e.name,force=True)
        cp.prepare(); print(cp.run()[0].ok)
