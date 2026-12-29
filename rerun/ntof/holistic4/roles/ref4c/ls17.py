exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read())
for r in range(224464,224512):
    try: L=url(r); f=uproot.open(XF('root://eospublic.cern.ch/'+L[0])); print(r,len(L),L[0][-50:],[(a,f['PSS'+a].num_entries) for a in 'ABCD' if 'PSS'+a in f],flush=True)
    except Exception as e: print(r,repr(e)[:80],flush=True)
