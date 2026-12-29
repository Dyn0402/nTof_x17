"""hist.py -- processing string (TNamed history) of each run, plastic block compared with run 224570; branches of PSSA. -> hist_<run>.txt, hist.log"""
import sys,difflib,re; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read())
H={}
for r in (224345,224450,224457,224466,224476,224489,224503,224570,224588,224678):
    f=uproot.open(XF('root://eospublic.cern.ch/'+url(r)[0])); h=f['history']; 
    try: t=str(h.member('fTitle'))+'\n'+str(h.member('fName'))
    except Exception: t='\n'.join(f'{k}: {v}' for b in getattr(h,'_bases',[]) for k,v in b.all_members.items())+'\n'+str(h)
    H[r]=t; open(f'hist_{r}.txt','w').write(t); print(r,len(t),f['PSSA'].num_entries,sorted(f['PSSA'].keys()))
P={r:'\n'.join(l.strip() for l in t.split('\n') if re.match(r'\s*#?\s*(PSS)',l)) for r,t in H.items()}
for r in P: print('=====',r,'PSS lines same as 224570:',P[r]==P[224570]); print(P[r][:1500] if P[r]!=P[224570] or r==224570 else '')
