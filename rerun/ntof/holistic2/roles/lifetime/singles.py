"""singles.py -- every window without protons (inside beam runs and beam-off runs >= 224608): singles spectra of plastics (MeV, 12B response) and wall groups (MeV, muon scale), trigger count, absolute time -> sing/<run>.npz ; pulse list of every beam run -> sing/pulses_<run>.npz"""
from ev import *
EP=np.array([.6,.8,1.,1.3,1.6,2.,2.5,3.,3.5,4.5,6.,8.,13.,30.]); EW=np.array([.11,.15,.2,.3,.4,.5,.7,1.,1.5,3.])
def one(f):
    r=int(f[-10:-4]); o=f'sing/{r}.npz'
    if os.path.exists(o) or r in(224622,224627,224651,224658,224706) or r<224500 or 224587<r<224597: return
    z=np.load(f); pt=z['pk_psTime']/1e9; g=pt>1e6; k=g&(z['pk_PulseIntensity']>3e11)
    np.savez(f'sing/pulses_{r}.npz',t=pt[k],q=z['pk_PulseIntensity'][k]/7e12,t0=pt[g].min(),t1=pt[g].max())
    ZB=z['ZB']; 
    if not len(ZB): return
    Z=z['ZP']; m=dict(zip(z['pk_BunchNumber'],pt)); i=np.searchsorted(ZB,Z['b']); n=len(ZB); SP=np.zeros((n,4,len(EP)-1),'i4'); SW=np.zeros((n,4,len(EW)-1),'i4')
    for a in range(4):
        for b in(0,1): s=(Z['det']==4+a)&(Z['ch']==b+1)&(Z['a']>20); np.add.at(SP[:,a],(i[s],np.digitize(E_of(a,b,Z['a'][s]),EP)-1) if False else tuple(x[(lambda e:(e>=EP[0])&(e<EP[-1]))(E_of(a,b,Z['a'][s]))] for x in(i[s],np.clip(np.digitize(E_of(a,b,Z['a'][s]),EP)-1,0,len(EP)-2))),1)
        for g_ in range(4):
            E=[]
            for v in(1,2): u=(Z['det']==a)&(Z['ch']==2*g_+v)&(Z['a']>=4); K_=Z['b'][u]*1e9+Z['t'][u]; o_=np.argsort(K_); E.append((K_[o_],Z['a'][u][o_],i[u][o_]))
            (ku,au,iu),(kv,av,_)=E
            if len(ku)<1 or len(kv)<2: continue
            j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); e=(au+av[j])/WE[a,g_]*WM[a,g_]; ok=(np.abs(kv[j]-ku)<60)&(e>=EW[0])&(e<EW[-1]); np.add.at(SW[:,a],(iu[ok],np.digitize(e[ok],EW)-1),1)
    e=np.load(f'ev/{r}.npz'); T=e['Z'] if 'Z' in e.files else np.zeros(0,[('b','i4'),('E','f4')]); nt=np.bincount(np.searchsorted(ZB,T['b']),minlength=n) if len(T) else np.zeros(n,int); nh=np.bincount(np.searchsorted(ZB,T['b'][T['E']>=5]),minlength=n) if len(T) else np.zeros(n,int)
    np.savez_compressed(o,b=ZB,t=np.array([m.get(b,0) for b in ZB]),SP=SP,SW=SW,nt=nt,nh=nh,on=(z['q']>1e11).any())
if __name__=='__main__':
    os.makedirs('sing',exist_ok=True)
    for f in sorted(glob.glob('red/lt_*.npz')): one(f)
    print(len(glob.glob('sing/2*.npz')))
