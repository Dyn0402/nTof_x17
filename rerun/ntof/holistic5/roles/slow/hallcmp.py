"""hallcmp.py -- pulses 1-7 MeV by time, prompt and wandered, for the hall variants (3He, .003-.6 eV) divided by the library's -> hallcmp.csv"""
from roomcmp import *
TT2=np.array([1.0079,5,9,14,19.95,40]); R=[]
def h(x):
    d=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3; e=x['p']; o=[]
    for f in(d<=1,d>1): k=(f[:,None]&(e>1)&(e<7)); n=k.sum(1); o.append((np.histogram(x['ms'],TT2,weights=n*x['w'])[0],np.histogram(x['ms'],TT2,weights=n*x['w']**2)[0]))
    return o
b=h(lib('3He'))
for t in('hall0','hallH','hallB','hallBB'):
    a=h(mine(t,1e6)); 
    for i,n in enumerate(('prompt','wandered')): f=a[i][0]/b[i][0]; e=np.sqrt(a[i][1])/b[i][0]; s=a[i][0].sum()/b[i][0].sum(); R.append(dict(tag=t,part=n,all=s,eall=a[i][1].sum()**.5/b[i][0].sum(),**{f'{x}':y for x,y in zip(TT2[:-1],f)},**{f'e{x}':y for x,y in zip(TT2[:-1],e)}))
    f=(a[0][0]+a[1][0])/(b[0][0]+b[1][0]); e=np.sqrt(a[0][1]+a[1][1])/(b[0][0]+b[1][0]); R.append(dict(tag=t,part='sum',**{f'{x}':y for x,y in zip(TT2[:-1],f)},**{f'e{x}':y for x,y in zip(TT2[:-1],e)}))
R=pd.DataFrame(R); R.to_csv('hallcmp.csv',index=False); pd.set_option('display.width',220); print('library',b[0][0].round(0),b[1][0].round(0)); print(R.round(2).to_string())
