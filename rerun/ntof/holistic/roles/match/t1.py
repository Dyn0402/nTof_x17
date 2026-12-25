from common import *; import uproot
for d in('/eos/experiment/ntof/data/x17/reproc/prod_v12','/eos/experiment/ntof/processing/official/done','/eos/experiment/ntof/processing/official/completed'):
    l=ls(d); print(d,None if l is None else (len(l),[n for n,_,_ in l][-5:]))
d='/eos/experiment/ntof/processing/official/completed/224640'; l=ls(d); print(l[:3] if l else l)
