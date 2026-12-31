from lib import *
F=pd.read_parquet('flags/run_161__stat090_dA700rA560_002.parquet').set_index('eventId'); G=sorted({float(os.path.basename(f)[2:-4]) for f in glob.glob('emu/3_*.npz')}); E={}
H={}
for g in G:
    for v,feu in zip('xy',(3,4)):
        z=np.load(f'emu/{feu}_{g}.npz'); z={a:z[a] for a in z.files}; f=F.reindex(z['evid']); arm=sel(f,25,76,0,0); on=arm==0; c=clusters(z).sort_values(['ev','n','q'],ascending=[True,False,False]).drop_duplicates('ev').set_index('ev').reindex(range(len(f))); h=(c.n>=3).to_numpy(); H[g,v]=h; q=np.where(h,c.q.fillna(0),0); E[g,v]=(h[on].mean(),*np.quantile(q[on],[.5,.6,.7]))
E=pd.DataFrame(E,index=['eff','q50','q60','q70']).T; print(E.unstack().round(3).to_string()); E.to_csv('emu_table.csv')
T=pd.read_csv('eff.csv'); T=T[(T.run=='run_161')&(T.tag=='loose')&(T.ch=='A')&(T.view!='xy')]; out=[]
for v in 'xy':
    e=E.xs(v,level=1); 
    for Vd in (500,600,700):
        q=T[(T['view']==v)&(T.Vd==Vd)].sort_values('Vm')
        for _,r in q.iterrows():
            for qq in ('q60','q70'):
                y=np.log(e[qq].clip(lower=1)); 
                if r[qq]<=0: continue
                m=np.log(r[qq]); lg=np.interp(m,y,np.log(e.index.values)); d=(y.max()-y.iloc[-2])/(np.log(1/.9)); lg=lg if m<y.max() else (m-y.max())/d
                out.append(dict(view=v,Vd=Vd,Vm=r.Vm,q=qq,lng=lg,err=r['l'+qq+'e'],eff=r.eff,eff_err=r.err,eff_emul=np.interp(lg,np.log(e.index.values),e.eff)))
O=pd.DataFrame(out); O.to_csv('gainA_emulated.csv',index=False)
for (v,Vd,qq),q in O.groupby(['view','Vd','q']):
    for lo,hi in ((510,570),(520,560)):
        m=(q.Vm>=lo)&(q.Vm<=hi); 
        if m.sum()<3: continue
        c,C=np.polyfit(q.Vm[m]-540,q.lng[m],1,w=1/q.err[m],cov='unscaled'); print(v,Vd,qq,lo,hi,f'{10*c[0]:.3f}+-{10*C[0,0]**.5:.3f} per 10 V, ln g(540)={c[1]:.3f}+-{C[1,1]**.5:.3f} chi2 {(((q.lng[m]-np.polyval(c,q.Vm[m]-540))/q.err[m])**2).sum():.1f}/{m.sum()-2}')
print(O[(O.q=='q60')&(O.Vd==700)].round(3).to_string())
