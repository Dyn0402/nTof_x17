import sys,datetime
from XRootD import client
fs=client.FileSystem('root://eospublic.cern.ch'); 
for l in open('/tmp/dw_ls.txt'):
    if 'candidates' in l:
        st,i=fs.stat(l.strip()); print(l.strip().split('dwave_test_2026-12-26/')[1],i.modtimestr)
