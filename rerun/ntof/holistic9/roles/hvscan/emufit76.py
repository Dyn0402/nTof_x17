from lib import *
F=pd.read_parquet('flags/run_76__acmeshOff_dr600_ri4_0029.parquet').set_index('eventId'); G=sorted({float(os.path.basename(f)[6:-4]) for f in glob.glob('emu/s76_3_*.npz')}); G=[g for g in G if g>=.13]
S=pd.read_csv('summary.csv'); S=S[(S.tag=='loose')&(S.grp=='71-76')]; T=pd.read_csv('eff.csv'); T=T[(T.tag=='loose')&(T.sub=='acmeshOff_dr600_ri4_0029')&(T.acq.str.contains(open('emu/s76_acq').read().strip()))]; out=[]; TB=[]
for a in 'ACD':
    for v,feu in zip('xy',FEU[a]):
        E=[]
        for g in G:
            z=np.load(f'emu/s76_{feu}_{g}.npz'); z={k:z[k] for k in z.files}; f=F.reindex(z['evid']); arm=sel(f,25,76,0,0); on=arm==ARMS.index(a); off=(arm>=0)&~on&~f[f'wall_{a}'].fillna(False).to_numpy(bool); c=clusters(z).sort_values(['ev','n','q'],ascending=[True,False,False]).drop_duplicates('ev').set_index('ev').reindex(range(len(f))); h=(c.n>=3).to_numpy(); q=np.where(h,c.q.fillna(0),0); p,b=h[on].mean(),h[off].mean(); E.append(((p-b)/(1-b),b,np.quantile(q[on],.6),np.quantile(q[on],.7)))
        E=np.array(E); y=np.log(np.maximum(E[:,2],1)); lg=np.log(G); TB+= [dict(ch=a,view=v,g=g,eff=e[0],acc=e[1],q60=e[2]) for g,e in zip(G,E)]
        for Vd in ((600,700) if a!='D' else (550,650)):
            q=S[(S.ch==a)&(S['view']==v)&(S.Vd==Vd)&S.lq60.notna()]; ln=np.interp(q.lq60,y,lg); er=np.hypot(q.lq60e,.08/np.sqrt(q.k)); m=(q.Vm<=555)&(ln<-.02); c,C=np.polyfit(q.Vm[m]-540,ln[m],1,w=1/er[m],cov='unscaled'); chi=(((ln[m]-np.polyval(c,q.Vm[m]-540))/er[m])**2).sum()
            print(a,v,Vd,f'true slope {10*c[0]:.3f}+-{10*C[0,0]**.5:.3f}/10V chi2 {chi:.1f}/{m.sum()-2}', ' eff meas/emul-shape:',' '.join(f'{int(V)}:{e:.2f}/{np.interp(l,lg,E[:,0]):.2f}' for V,e,l in zip(q.Vm,q.eff,ln))); out.append(dict(ch=a,view=v,Vd=Vd,slope=10*c[0],err=10*C[0,0]**.5,chi2=chi,ndf=int(m.sum()-2)))
pd.DataFrame(out).to_csv('gain76_emulated.csv',index=False); pd.DataFrame(TB).to_csv('emu76_table.csv',index=False)
