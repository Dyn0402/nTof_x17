"""build.py -- stored clusters -> per bar pulse: e, w (flux, x xs weight), w0, t, Z, kind, region, volume name id. Sources with kind 1, 2, 0. -> full_<set>.npz"""
import numpy as np,uproot,glob,os,sys,csv,gzip,json,pandas as pd; from collections import defaultdict; exec(open('sim.py').read().split("R='../../room/'")[0].split('"""',2)[2]); R='../../room/'
W=pd.read_csv('../../xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
REG=['target','chamber','wall','plastic','liquid','frame','floor','hall']; pre=lambda n,*p:any(n.startswith(x) for x in p)
def region(n,tag):
    if tag=='setup' or n=='World':
        if n=='World': return 'hall'
        if pre(n,'He3','Slab'): return 'target'
        if pre(n,'BackScint','BSc'): return 'plastic'
        if pre(n,'LS_','LiqScint'): return 'liquid'
        if pre(n,'Mech_plate','PlasticScint','Wall','SiPM','Trig','Scint','Tape','Plastic'): return 'wall'
        if pre(n,'Mech_'): return 'frame'
        return 'chamber'
    if pre(n,'h3_','b4h_') or tag=='b4cframe': return 'target'
    if tag=='pmts' or pre(n,'arm_plastic','arm_early'): return 'plastic'
    if tag in('bottles','trays') or pre(n,'arm_ls','b2_bottle'): return 'liquid'
    if pre(n,'wall_'): return 'wall'
    if pre(n,'mx17_','infn_board','arm_infn','b2_mbox'): return 'chamber'
    if pre(n,'bin_','arm_'): return 'frame'
    if pre(n,'pf_','pile_','rc_') or tag in('pile_pe','pile_pb','stack','lipe','pipe','collimator'): return 'floor'
    if n=='room_floor_low' or n=='fluka_floor': return 'floor'
    return 'hall'
if __name__=='__main__':
  for s,d,sub in (('npn','nplate','nplate'),('nph','nplate','nplate'),('b4n','b4n','b4n')):
    J=[l.split() for l in open(f'{R}condor/{sub}.sub')]; J=[f for f in J if len(f)==8 and f[1].isdigit() and f[0].rsplit('_',2)[0]==s and os.path.exists(f'{R}eos/{d}/{f[0]}_clu.root')]; tot=defaultdict(int); O=defaultdict(list); CC=defaultdict(float)
    for f in J: tot[f[3],f[4]]+=int(f[1])
    for f in J:
        w=N(float(f[3]),float(f[4]))/tot[f[3],f[4]]
        V={}
        for r in csv.DictReader(gzip.open(f'{R}eos/{d}/{f[0]}_tally.csv.gz','rt')):
            v=int(r['vol']); k=(r['name'],r['tag'],r['mat']); assert V.setdefault(v,k)==k; b=int(r['tb'])
            if r['kind']=='1' and 25<=b<=35: CC[region(k[0],k[1])+'|'+r['Z']+'|'+k[0]+'|'+k[2]]+=w*float(r['n'])*(.45 if b==35 else 1)
        a=uproot.open(f'{R}eos/{d}/{f[0]}_clu.root')['clu'].arrays(['p','g','arm','t','kind','Z','vol','x','y','z'],library='np')
        nmj=np.array([V[v][0] if v in V else '?' for v in a['vol']],dtype=object); a['reg']=np.array([REG.index(region(*V[v][:2])) if v in V else 7 for v in a['vol']]); a['nm']=nmj
        for b in(0,1):
            m=(a['p'][:,b]>.4)&(a['t']>1.0079e6)&(a['t']<19.95e6)&(a['kind']!=3); O['e'].append(a['p'][m,b]); O['bar'].append(np.full(m.sum(),b)); O['w0'].append(np.full(m.sum(),w)); O['gm'].append(a['g'][m].max(1))
            for k in('arm','t','kind','Z','x','y','z','reg','nm'): O[k].append(a[k][m])
    x={k:np.concatenate(v) for k,v in O.items()}; x['w']=x['w0']*np.where(x['kind']==1,LU[x['Z'],np.minimum((x['e']*2).astype(int),23)],1.); nm=sorted(set(x['nm'])); ix={n:i for i,n in enumerate(nm)}; un=(x['nm']=='?').sum(); x['nm']=np.array([ix[n] for n in x['nm']]); np.savez(f'full_{s}.npz',names=np.array(nm),**x); json.dump(CC,open(f'cap_{s}.json','w'))
    print(s,len(J),'unknown volumes',un); q=x['kind']==1
    for r in range(8):
        z=x['reg']==r; T=lambda m:round((x['w']*m*z).sum()); print('  ',REG[r].ljust(8),'soft',T((x['e']>1)&(x['e']<1.75)),'hard',T((x['e']>3)&(x['e']<7)),'hard from Al',T((x['e']>3)&(x['e']<7)&(x['Z']==13)),'captures',round(sum(v for k,v in CC.items() if k.startswith(REG[r]+'|'))), 'top hard',[(nm[i],round(float(v))) for v,i in sorted(((x['w'][z&(x['nm']==i)&(x['e']>3)].sum(),i) for i in np.unique(x['nm'][z])),reverse=True)[:6]])
