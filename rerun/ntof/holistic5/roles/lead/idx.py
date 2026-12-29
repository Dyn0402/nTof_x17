import sys; _a=sys.argv; exec(open('/media/ucla/work/ntof_pass2/holistic5/lead/xio.py').read())
for r in range(int(_a[1]),int(_a[2])):
    try: fs_=url(r)
    except Exception as e: continue
    try:
        f=uproot.open(XF('root://eospublic.cern.ch/'+fs_[0])); ib=f['index']; ks=ib.keys(); q=ib['PulseIntensity'].array(library='np'); d=ib['Date'].array(library='np') if 'Date' in ks else ib['date'].array(library='np') if 'date' in ks else [0]; t=ib['Time'].array(library='np') if 'Time' in ks else ib['time'].array(library='np') if 'time' in ks else [0]
        ps=f['PSSA'].num_entries if 'PSSA' in f else 0
        print(r,len(fs_),len(q),f'{q.sum():.3g}',d[0],t[0],ps,fs_[0],flush=True)
    except Exception as e: print(r,'FAIL',repr(e)[:80],flush=True)
