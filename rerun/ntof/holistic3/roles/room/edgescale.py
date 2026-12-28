"""edgescale.py -- share of the pulses whose photon was born in the rear sheet, and what is left without it; per decade for none and 3He (with sheet: sheet-born pulses removed) against the runs without the sheet. Tests the scaling of the edge source."""
import sys,os,numpy as np,csv,gzip; sys.path.insert(0,'.'); import ana; from base import *
S=lambda n:n.startswith(('wall_al_6_A','wall_al_6_B','wall_al_6_C','wall_al_7_D')) or 'plate_out' in n
M={'none':('eos/july','condor/july.sub','jn_'),'3He':('eos/wrap','condor/wrap.sub','w20_'),'B4C':('eos/var2','condor/var2.sub','b4h_'),'edge none lead':('eos/mains2','condor/mains2.sub','rn_no_ins'),'edge none nolead':('eos/mains2','condor/mains2.sub','rn_no_nopb'),'edge 3He lead':('eos/mains2','condor/mains2.sub','rn_he_ins'),'none NP':('eos/nplate','condor/nplate.sub','npn_'),'3He NP':('eos/nplate','condor/nplate.sub','nph_'),'B4C NP':('eos/b4n','condor/b4n.sub','b4n_')}
rng=np.random.default_rng(2); T={}
for s,(d,sub,pre) in M.items():
    J={t:j for t,j in ana.jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{d}/{t}_clu.root')}; n={}
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    for t,j in J.items():
        a=ana.uproot.open(f'{d}/{t}_clu.root')['clu'].arrays(['p','arm','t','kind','vol'],library='np'); V=set()
        if 'NP' not in s:
            for r in csv.DictReader(gzip.open(f'{d}/{t}_tally.csv.gz','rt')):
                if S(r['name']): V.add(int(r['vol']))
        w=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]; q=(a['t']>T0*1e6)&(a['t']<T1*1e6)&(a['kind']!=3); sh=np.isin(a['vol'],list(V))&(a['kind']==1)
        for arm,A in enumerate('DBAC'):
            for i in(0,1):
                k=q&(a['arm']==arm)&(a['p'][:,i]>.3); e=smear(a['p'][k,i],rng.normal(size=k.sum()),P.a[f'{A}{i+1}'],P.b[f'{A}{i+1}'])
                for l,(x,y) in dict(soft=(1,1.75),hard=(3,7)).items():
                    m=(e>x)&(e<y); dec='edge' if 'edge' in s else t.split('_')[1]; v=T.setdefault((s,dec),{}).setdefault(l,np.zeros(4)); v+=[w*m.sum(),w*(m&sh[k]).sum(),w*w*m.sum(),0]
for (s,dec),r in T.items():
    if 'NP' in s: continue
    o=T.get((s+' NP',dec)); print(f'{s:17s}{dec:5s}',*[f"{l} {v[0]:7.1f} +-{v[2]**.5:5.1f} sheet {v[1]:6.1f} rest {v[0]-v[1]:7.1f}"+(f" run without {o[l][0]:7.1f} +-{o[l][2]**.5:5.1f} = x{o[l][0]/max(v[0]-v[1],1e-9):.2f}" if o else '')+' |' for l,v in r.items()])
