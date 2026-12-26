import sys,glob,os; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/calo']; sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
import xf2 as xio,uproot
from XRootD import client
D='/eos/experiment/ntof/data/x17/full_sim'; fs=client.FileSystem('root://eospublic.cern.ch'); st,l=fs.dirlist(D); print([e.name for e in l if 'b12' in e.name.lower()])
S=[e.name for e in l if e.name.startswith('b12_cfrp_ear2_g3163d6b_m2')][0]; st,l=fs.dirlist(D+'/'+S); n=sorted(e.name for e in l); print(len(n),n[:5]); f=uproot.open(xio.XF(f'root://eospublic.cern.ch/{D}/{S}/'+[x for x in n if x.endswith('.root')][0])); print(f.classnames()); print(f['EventTree'].keys()); print(f['EventTree'].arrays(library='np',entry_stop=3)); print(f['HitTree'].keys(),f['HitTree'].num_entries)
