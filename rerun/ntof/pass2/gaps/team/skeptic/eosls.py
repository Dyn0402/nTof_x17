from XRootD import client
fs=client.FileSystem('root://eospublic.cern.ch')
s,l=fs.dirlist('/eos/experiment/ntof/data/x17/july_beam/runs/run_149/cosbounce_cos_0076',2 if False else 0);print(s.message,[e.name for e in l] if l else None)
s,l=fs.dirlist('/eos/experiment/ntof/data/x17/july_beam/runs/run_149/cosbounce_cos_0076/decoded_root');print(s.message,[e.name for e in l] if l else None)
