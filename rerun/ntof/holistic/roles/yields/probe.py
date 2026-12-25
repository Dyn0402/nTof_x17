import sys,xio,uproot,time
f=uproot.open(xio.XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{sys.argv[1]}.root'))
print(f.file.source if 0 else '',{k:(o.num_entries if hasattr(o,'num_entries') else o.classname) for k,o in ((k,f[k]) for k in f.keys())})
t=f['WALA']; print({b:(t[b].typename,t[b].compressed_bytes) for b in t.keys()}); 
i=f['index'] if 'index' in f else None
if i: print(i.keys()); print({k:i[k].array(library='np')[:5] for k in i.keys()})
p=f['PKUP']; print({k:p[k].array(library='np')[:6] for k in p.keys()})
