import sys,glob,os
from XRootD import client
cp=client.CopyProcess()
for f in sorted(glob.glob(sys.argv[1]+'/*.parquet')): cp.add_job(os.path.abspath(f),'root://eospublic.cern.ch/'+sys.argv[2]+'/'+os.path.basename(f),checksummode='end2end',checksumtype='adler32',mkdir=True,force=False)
cp.prepare(); st,res=cp.run(); bad=[r for r in res if not r['status'].ok]; print('copied',len(res)-len(bad),'failed',len(bad),bad[:1])
