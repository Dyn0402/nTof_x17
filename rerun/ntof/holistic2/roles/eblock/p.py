s=open('recov.py').read()
s=s.replace("def fit(z,name='W',it=4):\n    m=np.flatnonzero(z['ok']&(z['ms']>1.5)&(z['ms']<40))","def fit(z,name='W',it=4,cls='ded'):\n    m=np.flatnonzero(z['ok']&(z['ms']>1.5)&(z['ms']<40)&((z['I']>=600)==(cls=='ded')))")
s=s.replace("g=.8*np.log(I/500)","g=0.*I")
s=s.replace("Tu=T[use]; Yu=Y[:,use]","u3=np.flatnonzero(use)[::3]; Tu=T[u3].astype(np.float32); Yu=Y[:,u3]").replace("lt=np.log(z['ms'][m])","lt=np.log(z['ms'][m]).astype(np.float32)")
s=s.replace("X=lt[:,None]-Tu[None]-g[bi]","g-=np.median(g); X=lt[:,None]-Tu[None]-g[bi]").replace("gg=np.linspace(-1.6,1.2,113)","gg=np.linspace(-1.2,1.2,97,dtype=np.float32)").replace("clip(L.argmax(),1,111)","clip(L.argmax(),1,95)")
s=s.replace("k,f=a; r=fit(load(f'state/{k}_{f}.npz')); return k,f,r","k,f=a; z=load(f'state/{k}_{f}.npz'); return k,f,{c:fit(z,cls=c) for c in ('ded','par') if ((z['I']>=600)==(c=='ded'))[z['ok']].sum()>300}")
i=s.index("        for k,f,r in p.imap"); j=s.index("    pd.concat(A)")
s=s[:i]+"""        for k,f,R in p.imap_unordered(job,todo):
            for c,r in R.items():
                A.append(pd.DataFrame(dict(key=k,feu=f,cls=c,ch=np.arange(512),lnT=r['T'],err=r['eT'],live=r['live'],S=r['S']))); B.append(pd.DataFrame(dict(key=k,feu=f,cls=c,bunch=r['bunch'],I=r['I'],lng=r['g'],err=r['eg'],n=r['n']))); print(k,f,c,'S',round(r['S'],3),'far wrong',round(r['frac_bad'],4),'pulses',len(r['bunch']),'T10/50/90',np.exp(np.percentile(r['T'][r['live']],[10,50,90])).round(1),'sd g',r['g'].std().round(3),flush=True)
"""+s[j:]
open('recov.py','w').write(s)
