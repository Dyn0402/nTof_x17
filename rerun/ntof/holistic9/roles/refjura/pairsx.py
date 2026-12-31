# expectation of the A-C pairs with efficiencies against slope put into the simulated crossing and two-electron terms (code of cross/predict.py read only)
import os,sys,json; MYD='/media/ucla/work/ntof_pass2/holistic9/refjura/'; os.chdir('/media/ucla/work/ntof_pass2/holistic5/cross'); src=open('predict.py').read(); src=src[:src.index('def phot(kind)')]; exec(src)
W0=weights(SM,fr=FR); T=json.load(open(MYD+'effslope.json')); B=np.array([0,.03,.06,.1,.15,.2,.3,.4,.5])
def tw(j):
    o=[]
    for i in '12': a=j['arm'+i].to_numpy(); v=[(j[f'p{c}{i}']/j[f'pz{i}']).abs().to_numpy(float) for c in 'xy']; o.append((a,v))
    return o
def meas(j,views='xy',shift=None):
    w=np.ones(len(j))
    for a,v in tw(j):
        for q,c in enumerate('xy'):
            if c not in views: continue
            for k,l in((2,'A'),(3,'C')): t=np.array(T[f'{l}t{c}'] if f'{l}t{c}' in T else T[f'{l}at{c}']); t=t if shift is None else t+shift[l+c]*np.array(T[f'{l}at{c}e']); m=a==k; w[m]*=t[np.clip(np.digitize(v[q][m],B)-1,0,7)]
    return w
def step(j,L,w0,views='y'):
    w=np.ones(len(j))
    for a,v in tw(j):
        for q,c in enumerate('xy'):
            if c in views: w*=np.where(v[q]<w0,1-L,1.)
    return w
def tot(cut,cut2):
    c=cross(0.,W0,cut=cut); T2_=0; o={}
    te={k:0 for k in CL}
    for m,G in T2:
        z=None
        for k in CL: te[k]=te[k]+G['W'][:,m[k]].sum(1)*cut2
    for k in CL: o[k]=c[k][0]+B0[k]+te[k]
    return o,c
V={'main':None,'measured, y and x':meas(SM),'measured, y':meas(SM,'y'),'jura: chamber x .775 for |ty|<.13':step(SM,.225,.13),'jura all in one, x .6 per chamber':step(SM,.4,.13),'x .92 for |tx|<.05 and |ty|<.05':step(SM,.08,.05,'xy'),'x .77 for |tx| or |ty|<.13':step(SM,.225,.13,'xy')}
rg=np.random.default_rng(4); 
for q in range(6): V[f'measured, tables varied {q}']=meas(SM,shift={a+c:rg.normal(size=8) for a in 'AC' for c in 'xy'})
O=[]
for n,c in V.items():
    o,_=tot(c,1.); g=lambda k:o[k]; O.append(dict(case=n,region=g(('std','reg','in')).sum(),reg_early=g(('std','reg','in'))[:2].sum(),above=g(('std','abv','in')).sum(),ring_reg=g(('std','reg','out')).sum(),ring_abv=g(('std','abv','out')).sum())); print({k:(round(v,1) if k!='case' else v) for k,v in O[-1].items()},flush=True)
pd.DataFrame(O).to_csv(MYD+'pairs_eff.csv',index=False)
