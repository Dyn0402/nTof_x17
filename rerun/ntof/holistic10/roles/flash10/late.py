"""late.py -- energy in the drift gas from the room runs (gas/*_gas.csv) -> electrons per pulse of 8.5e12 p, chamber mean, per target, beam-energy window, time; what is NOT in the flash budget yet; the same scaled with the plastic pulses measured / simulated. -> late.csv, late.json"""
import sys,json,os,numpy as np,pandas as pd; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/media/ucla/work/ntof_pass2/holistic3/room']
FL={'th':5.16e6,'e0':4.24e6,'e3':5.01e6,'e5':9.69e6,'e6':6.62e6,'e7':2.22e6}
edge=np.r_[0,1e3*10**(np.arange(0,60)/8)]/1e6  # ms, lower edges of the bins
runs=[l.split() for l in open('gas/runs.txt')]; D=[]
for t,n,*_ in runs:
    d=pd.read_csv(f'gas/{t}_gas.csv',comment='#'); g,k=t.split('_'); n=int(n)*(sum(x[0][:2]=='r_' for x in runs) if g=='r' else 1)
    if g=='r':
        import ana; w=ana.halo_n('--halo@S2_rest.npy',.001,2e9)/n
    else: w=FL[k]/n
    d['w']=w*8.5/7; d['g']=g; d['k']=k; d['e']=d.keV*1e3/26*d.w; d['v']=(d.keV2*1e6/26**2)*d.w**2; d['setup']=d.tag=='setup'; d=d[~((d.kind==2)&(d.Z==18))].copy(); D.append(d); print(t,n,'%.3g'%w,'gas MeV',round(d.keV.sum()/1e3,1),'hits',d.n.sum(),sorted(d.tag.astype(str).unique())[:8])
D=pd.concat([x for x in D if len(x)]); D['t']=edge[D.tb.astype(int).values]; D.to_parquet('gas_all.parquet')
B=pd.read_csv('bars.csv'); O=[]; Tn={'n':'none','b':'b4c','h':'he'}
def S(m): return D[m].e.sum()/4/1e6,np.sqrt(D[m].v.sum())/4/1e6
bins=[0,.1,1,3.16,10,17.8,100]
for g,tg in Tn.items():
    print('\n',tg,'electrons 1e6 per chamber and 8.5e12 p; columns = time from [ms]',bins[:-1])
    for nm,ks in(('<1 keV',('th','e0')),('>1 keV',('e3','e5','e6','e7'))):
        for su in(True,False):
            r=[S((D.g==g)&D.k.isin(ks)&(D.setup==su)&(D.t>=a*.99)&(D.t<b*.99)) for a,b in zip(bins,bins[1:])]; print(f'  beam n {nm} made in','set-up' if su else 'room  ',' '.join('%.3f+-%.3f'%x for x in r),'sum %.3f'%sum(x[0] for x in r)); O+=[dict(target=tg,window=nm,setup=su,t0=a,t1=b,e=x[0],err=x[1]) for a,b,x in zip(bins,bins[1:],r)]
r=[S((D.g=='r')&(D.t>=a*.99)&(D.t<b*.99)) for a,b in zip(bins,bins[1:])]; print('\n field outside the beam',' '.join('%.3f+-%.3f'%x for x in r)); O+=[dict(target='halo',window='all',setup=False,t0=a,t1=b,e=x[0],err=x[1]) for a,b,x in zip(bins,bins[1:],r)]
pd.DataFrame(O).to_csv('late.csv',index=False)
