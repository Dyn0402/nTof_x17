import uproot,glob,os,numpy as np
from concurrent.futures import ThreadPoolExecutor
D='/eos/experiment/ntof/processing/Users/'
L=sorted(d for d in os.listdir(D) if len(d)==6 and d[0]=='2' and d<'2200')
def f(d):
    try:
        g=[]
        for r,_,ff in os.walk(D+d):
            g+=[r+'/'+x for x in ff if x.endswith('.root') and x.startswith('run')]
            if len(g)>2: break
        if not g: return d+' empty'
        t=uproot.open(g[0]); k=[a.split(';')[0] for a in t.keys()]; o=d+' '+g[0][len(D):]+' '+str(k)
        if 'PKUP' in k: p=t['PKUP']; o+=' '+str(p['date'].array(entry_stop=1,library='np'))+' n=%d PI=%.3g'%(p.num_entries,np.median(p['PulseIntensity'].array(library='np')))
        if 'SILI' in k: o+=' SILI=%d'%t['SILI'].num_entries
        return o
    except Exception as e: return d+' ERR '+str(e)[:60]
with ThreadPoolExecutor(4) as ex:
    for l in ex.map(f,L[::9]): print(l,flush=True)
