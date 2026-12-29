"""mc.py -- what the simulated late pulses are made of: independent neutrons, weights, energy of the beam neutron, place and nucleus of the capture, decays"""
import io,os,re
exec(open('/media/ucla/work/ntof_pass2/holistic5/slow/wfit.py').read().split("if __name__")[0]); os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a')
for p in PERS:
    x=X[p]; print('\n==',p,[k for k in x][:25] if p=='none' else ''); e=x['p']; hit=((e>1)&(e<2.5)).sum(1); dl=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3; ev=x['job'].astype(np.int64)*10**8+x['ev']
    for t0,t1 in((1.008,3.6),(5,7),(14,20),(20,40),(50,79)):
        for n,c in(('dir',dl<=1),('wand',dl>1)):
            k=c&(hit>0)&(x['ms']>t0)&(x['ms']<t1); w=x['w'][k]*hit[k]
            if not k.sum(): print(t0,n,0); continue
            E=x['E0'][k]; H=np.histogram(E,[0,.003,.01,.03,.1,1,100,1e4,1e6,1e10],weights=w)[0]/w.sum(); r=np.sqrt((x['x'][k]**2+x['y'][k]**2+x['z'][k]**2)); r=r/10 if r.max()>3000 else r
            print(f'{t0:5}-{t1:<3} {n:4} sum {w.sum():7.1f} clusters {k.sum():5d} neutrons {len(np.unique(ev[k])):5d} max w share {w.max()/w.sum():.3f} | E0 <3m <10m <30m <.1 <1 <100 <10k <1M >: {H.round(2)} | kind {dict(zip(*np.unique(x["kind"][k],return_counts=True)))} H {w[x["Z"][k]==1].sum()/w.sum():.2f} | r med {np.median(r):.0f}')
