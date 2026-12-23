import sys
from XRootD import client
p=client.CopyProcess();p.add_job(sys.argv[1],sys.argv[2],force=True);p.prepare();print(p.run())
