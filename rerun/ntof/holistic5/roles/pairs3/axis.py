"""axis.py -- the selection itself moved to the axis of the wrap (simulated pose + single-track shift) in data and model. -> axis.csv"""
s=open('pose1.py').read(); i=s.index("if __name__=='__main__':"); exec(s[:i],globals())
O=build(); T=[]
def cnt(CP,AXX,P):
    global CAP0,AX0; CAP0,AX0=CP,AXX; r=evaluate(O,(1.5,-.7,.7),nx=NX); A=AXX/np.linalg.norm(AXX)
    def re(z): f=lambda c,i:z[[f'{c}_{x}{i}' for x in 'xyz']].to_numpy(float); do,V,c=simlib.lines(f('p0',1),f('d',1),f('p0',2),f('d',2)); v=V-CP; return z.assign(vax=np.linalg.norm(v-(v@A)[:,None]*A,axis=1))
    a,b=re(inn),re(nb_[nb_.inn]); R=dict(case=P)
    for k in ('std','height','doca'): R[k]=int(cls(a,k,'reg','in').sum()); R[k+'_m']=r[f'{k}_reg_in']+BKG[f'{k}_reg_in']
    for l,h in (('ND',True),('N0',False)):
        for n,x,y in (('in',0,20),('out',20,60)): z=b[(b.pair.str.contains('D')==h)&(b.vax>=x)&(b.vax<y)]; R[f'{l}_{n}']=len(z); R[f'{l}_{n}_m']=r[f'{l}_{n}']+BKG[f'{l}_{n}']
    T.append(R)
cnt(CAP0,AX0,'axis used until now'); cnt(np.array([-13.3,-35.7,-8.8]),np.array([-.049,1.,.159]),'axis of the wrap from single tracks'); T=pd.DataFrame(T); T.to_csv('axis.csv',index=False); print(T.round(1).set_index('case').T.to_string())
