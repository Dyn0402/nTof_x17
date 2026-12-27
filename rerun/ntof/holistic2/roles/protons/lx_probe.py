"""which done files (EAR2) have PKUP/SILI, their beam date and SILI size"""
import uproot,sys,glob,numpy as np
from concurrent.futures import ThreadPoolExecutor
D='/eos/experiment/ntof/processing/official/done/'
rs=[l.split()[1] for l in open('/tmp/dneff_done.txt') if int(l.split()[2])>2e6]
pick=rs[::int(sys.argv[1])]
def f(n):
    try:
        t=uproot.open(D+n); k=[a.split(';')[0] for a in t.keys()]; p=t['PKUP']; d=p['date'].array(entry_stop=1,library='np'); pi=p['PulseIntensity'].array(library='np')
        s=t['SILI'].num_entries if 'SILI' in k else 0
        return f"{n} {d} n={len(pi)} PI med={np.median(pi):.3g} SILI={s} {[a for a in k if a not in('index','history')]}"
    except Exception as e: return n+' ERR '+str(e)[:80]
with ThreadPoolExecutor(4) as ex:
    for l in ex.map(f,pick): print(l,flush=True)
