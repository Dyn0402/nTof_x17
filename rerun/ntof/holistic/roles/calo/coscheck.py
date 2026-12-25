"""Independent check of the 12B response: cosmic spectra (beam-off) of the 8 bars at equal integral rate.  If every bar had the right scale and linearity, N(>E) would agree between bars of the same orientation."""
from lib import *
R=pd.read_csv('b12_response.csv').set_index(['arm','bar']); c=add(data(OFF)); T=len(pulses(OFF))*.08; rows=[]
def inv(x,f,q): return x/(f-q*x)   # P_obs -> E
c=c[c.Wm>=.32]
print('E at which the integral cosmic rate of the bar equals the given value (mHz):'); ra=[1500,1000,600,300,150,80,40,20]
for a in 'ABCD':
    for b in(1,2):
        x=np.sort(c.loc[(c.arm==ARM.index(a))&(c.bar==b),'P'].to_numpy())[::-1]; r=R.loc[(a,b)]; q=np.array([x[int(v*1e-3*T)] if v*1e-3*T<len(x) else np.nan for v in ra]); rows.append([a+str(b)]+list(q.round(2))+list(inv(q,r.f,r.c).round(2)))
print(pd.DataFrame(rows,columns=['bar']+[f'mu{v}' for v in ra]+[f'b12_{v}' for v in ra]).to_string())
